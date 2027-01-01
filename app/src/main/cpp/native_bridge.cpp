#include "benchmark_runner.h"
#include "training_engine.h"
#include "qnn/qnn_transformer.h"
#include "nicopedia_hvx_muon.h"
#include "qnn/nicopedia_loss1c_headless.h"

#include <android/log.h>
#include <jni.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kLogTag = "PhoneLMBench";

std::atomic_bool gStopRequested{false};
std::atomic_bool gRunning{false};
// A Kotlin stop can arrive after the worker is accepted but before the
// synchronous JNI method has entered.  Keep that request separate from the
// per-run flag so the method cannot erase it with its normal reset.
std::mutex gStopStateMutex;
bool gNativeCallEntered = false;
bool gPendingStop = false;

struct GenerationProgressSnapshot {
    std::string phase = "idle";
    uint32_t generatedBytes = 0;
    uint32_t maxNewBytes = 0;
    uint64_t qnnExecuteAttempts = 0;
    uint64_t qnnExecuteSuccesses = 0;
    uint64_t qnnExecuteFailures = 0;
    bool cpuFallback = false;
    bool finite = true;
    std::string generatedHex;
    std::chrono::steady_clock::time_point started{};
};

std::mutex gGenerationProgressMutex;
GenerationProgressSnapshot gGenerationProgress;

std::string progressField(const std::string& message, const char* key) {
    const std::string prefix = std::string(key) + "=";
    size_t offset = 0;
    while (offset <= message.size()) {
        const size_t end = message.find('\n', offset);
        const std::string line = message.substr(offset, end - offset);
        if (line.rfind(prefix, 0) == 0) return line.substr(prefix.size());
        if (end == std::string::npos) break;
        offset = end + 1;
    }
    return {};
}

uint64_t progressUnsigned(const std::string& message, const char* key,
                          uint64_t fallback) {
    const std::string value = progressField(message, key);
    if (value.empty()) return fallback;
    try { return std::stoull(value); } catch (...) { return fallback; }
}

void resetGenerationProgress(uint32_t maxNewBytes) {
    std::lock_guard<std::mutex> lock(gGenerationProgressMutex);
    gGenerationProgress = {};
    gGenerationProgress.phase = "preparing";
    gGenerationProgress.maxNewBytes = maxNewBytes;
    gGenerationProgress.started = std::chrono::steady_clock::now();
}

void observeGenerationProgress(const std::string& message) {
    std::lock_guard<std::mutex> lock(gGenerationProgressMutex);
    const std::string phase = progressField(message, "phase");
    if (!phase.empty()) gGenerationProgress.phase = phase;
    gGenerationProgress.generatedBytes = static_cast<uint32_t>(progressUnsigned(
        message, "generated_bytes", gGenerationProgress.generatedBytes));
    gGenerationProgress.maxNewBytes = static_cast<uint32_t>(progressUnsigned(
        message, "max_new_bytes", gGenerationProgress.maxNewBytes));
    gGenerationProgress.qnnExecuteAttempts = progressUnsigned(
        message, "qnn_execute_attempts", gGenerationProgress.qnnExecuteAttempts);
    gGenerationProgress.qnnExecuteSuccesses = progressUnsigned(
        message, "qnn_execute_successes", gGenerationProgress.qnnExecuteSuccesses);
    gGenerationProgress.qnnExecuteFailures = progressUnsigned(
        message, "qnn_execute_failures", gGenerationProgress.qnnExecuteFailures);
    const std::string fallback = progressField(message, "cpu_fallback");
    if (!fallback.empty()) gGenerationProgress.cpuFallback = fallback == "true";
    const std::string finite = progressField(message, "finite");
    if (!finite.empty()) gGenerationProgress.finite = finite == "true";
    const std::string generatedHex = progressField(message, "generated_hex");
    if (!generatedHex.empty() || gGenerationProgress.generatedBytes == 0)
        gGenerationProgress.generatedHex = generatedHex;
}

void finishGenerationProgress(bool success) {
    std::lock_guard<std::mutex> lock(gGenerationProgressMutex);
    gGenerationProgress.phase = success ? "completed" : "failed";
}

void beginNativeCall() {
    std::lock_guard<std::mutex> lock(gStopStateMutex);
    gStopRequested.store(gPendingStop, std::memory_order_release);
    gPendingStop = false;
    gNativeCallEntered = true;
}

void logcat(const std::string& message) {
    __android_log_print(ANDROID_LOG_INFO, kLogTag, "%s", message.c_str());
}

jstring toJavaString(JNIEnv* env, const std::string& value) {
    return env->NewStringUTF(value.c_str());
}

std::string failedReport(const std::string& error) {
    return "RESULT\n"
           "backend_requested=UNKNOWN\n"
           "backend_actual=UNINITIALIZED\n"
           "fallback_detected=false\n"
           "nan_detected=false\n"
           "status=FAILED\n"
           "error=" + error;
}

class RunningGuard {
public:
    ~RunningGuard() {
        std::lock_guard<std::mutex> lock(gStopStateMutex);
        gNativeCallEntered = false;
        gPendingStop = false;
        gRunning.store(false, std::memory_order_release);
    }
};

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeGetEnvironmentInfo(
    JNIEnv* env, jobject /* receiver */) {
    try {
        const auto report = phonelm::BenchmarkRunner::environmentReport();
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = failedReport(std::string("environment probe exception: ") + exception.what());
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = failedReport("environment probe unknown exception");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeGetQnnStatus(
    JNIEnv* env, jobject /* receiver */) {
    try {
        const auto report = phonelm::TrainingEngine::capabilityReport();
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("qnn_status=FAILED\nerror=") + exception.what();
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunHvxMuonOptimizerBenchmark(
    JNIEnv* env, jobject /* receiver */) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel))
        return toJavaString(env, failedReport("a benchmark is already running"));
    RunningGuard guard;
    beginNativeCall();
    try {
        const auto report = phonelm::nicopedia_hvx_muon::benchmarkActualOptimizerPath();
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("HVX_MUON_OPTIMIZER_BENCHMARK\nstatus=FAILED\nerror=") +
                            exception.what() + "\nfallback=false\n";
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunHtpMuonValidation(
    JNIEnv* env, jobject /* receiver */) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel))
        return toJavaString(env, failedReport("a benchmark is already running"));
    RunningGuard guard;
    beginNativeCall();
    try {
        const auto report = phonelm::qnn::runHtpMuonValidation();
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("HTP_MUON_VALIDATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string("HTP_MUON_VALIDATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunHtpMuonNsStageProbe(
    JNIEnv* env, jobject /* receiver */) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel))
        return toJavaString(env, failedReport("a benchmark is already running"));
    RunningGuard guard;
    beginNativeCall();
    try {
        const auto report = phonelm::qnn::runHtpMuonNsStageProbe();
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("HTP_MUON_NS_STAGE_PROBE\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string("HTP_MUON_NS_STAGE_PROBE\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunBenchmark(
    JNIEnv* env,
    jobject /* receiver */,
    jint backend,
    jint batchSize,
    jint dimension,
    jint steps,
    jint warmupSteps,
    jfloat learningRate,
    jlong seed,
    jobject progressCallback) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        const auto report = failedReport("a benchmark is already running");
        logcat(report);
        return toJavaString(env, report);
    }
    RunningGuard guard;
    beginNativeCall();

    jmethodID progressMethod = nullptr;
    if (progressCallback != nullptr) {
        jclass callbackClass = env->GetObjectClass(progressCallback);
        if (callbackClass != nullptr) {
            progressMethod = env->GetMethodID(
                callbackClass, "onNativeProgress", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(callbackClass);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            progressMethod = nullptr;
        }
    }

    bool callbackEnabled = progressCallback != nullptr && progressMethod != nullptr;
    auto sink = [&](const std::string& message) {
        logcat(message);
        if (!callbackEnabled) {
            return;
        }
        jstring javaMessage = toJavaString(env, message);
        if (javaMessage == nullptr) {
            callbackEnabled = false;
            return;
        }
        env->CallVoidMethod(progressCallback, progressMethod, javaMessage);
        env->DeleteLocalRef(javaMessage);
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            callbackEnabled = false;
            logcat("progress_callback_error=true");
        }
    };

    phonelm::TrainingConfig config;
    config.backend = static_cast<phonelm::BackendKind>(backend);
    config.batchSize = batchSize;
    config.dimension = dimension;
    config.steps = steps;
    config.warmupSteps = warmupSteps;
    config.learningRate = learningRate;
    config.seed = static_cast<std::uint64_t>(seed);

    try {
        const auto report = phonelm::BenchmarkRunner::run(config, gStopRequested, sink);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = failedReport(std::string("native exception: ") + exception.what());
        sink(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = failedReport("unknown native exception");
        sink(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunExecutionMode(
    JNIEnv* env,
    jobject /* receiver */,
    jint executionMode,
    jint batchSize,
    jint dimension,
    jint hiddenDimension,
    jint outputDimension,
    jint steps,
    jint warmupSteps,
    jfloat learningRate,
    jlong seed,
    jint sampleCount,
    jint epochs,
    jint measuredSteps,
    jint correctnessInterval,
    jboolean benchmarkMode,
    jint seedSelectionMode,
    jint trainingStabilityMode,
    jint depthPairInitMode,
    jint checkpointSelectionMode,
    jboolean diagnosticTrajectory,
    jstring diagnosticCheckpointDir,
    jint diagnosticResumeStep,
    jint diagnosticCheckpointInterval,
    jint nicopediaLearningRateSchedule,
    jint nicopediaDecayStartStep,
    jint nicopediaDecayEndStep,
    jint nicopediaScheduleTotalSteps,
    jfloat nicopediaTargetLearningRate,
    jboolean nicopediaExperimentFork,
    jfloat nicopediaParentLearningRate,
    jint nicopediaOptimizer,
    jint attentionGate,
    jfloat nicopediaMuonLearningRate,
    jfloat nicopediaMuonMomentum,
    jint nicopediaMuonNsSteps,
    jboolean nicopediaMuonNesterov,
    jobject progressCallback) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        const auto report = failedReport("a benchmark is already running");
        logcat(report);
        return toJavaString(env, report);
    }
    RunningGuard guard;
    beginNativeCall();

    jmethodID progressMethod = nullptr;
    if (progressCallback != nullptr) {
        jclass callbackClass = env->GetObjectClass(progressCallback);
        if (callbackClass != nullptr) {
            progressMethod = env->GetMethodID(
                callbackClass, "onNativeProgress", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(callbackClass);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            progressMethod = nullptr;
        }
    }
    bool callbackEnabled = progressCallback != nullptr && progressMethod != nullptr;
    std::string lastProgressMessage;
    auto sink = [&](const std::string& message) {
        lastProgressMessage = message;
        logcat(message);
        if (!callbackEnabled) return;
        jstring javaMessage = toJavaString(env, message);
        if (javaMessage == nullptr) {
            callbackEnabled = false;
            return;
        }
        env->CallVoidMethod(progressCallback, progressMethod, javaMessage);
        env->DeleteLocalRef(javaMessage);
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            callbackEnabled = false;
            logcat("progress_callback_error=true");
        }
    };

    phonelm::TrainingConfig config;
    config.backend = phonelm::BackendKind::CPU;
    config.batchSize = batchSize;
    config.dimension = dimension;
    config.hiddenDimension = hiddenDimension;
    // The Nicopedia HTP path reads its FFN width separately so its checkpoint
    // identity does not borrow generic-MNN semantics at the call site.
    config.feedForwardDimension = hiddenDimension;
    config.outputDimension = outputDimension;
    config.steps = steps;
    config.warmupSteps = warmupSteps;
    config.learningRate = learningRate;
    config.seed = static_cast<std::uint64_t>(seed);
    config.sampleCount = sampleCount;
    config.epochs = epochs;
    config.measuredSteps = measuredSteps;
    config.correctnessInterval = correctnessInterval;
    config.benchmarkMode = benchmarkMode == JNI_TRUE;
    config.seedSelectionMode = static_cast<int>(seedSelectionMode);
    config.trainingStabilityMode = static_cast<int>(trainingStabilityMode);
    config.depthPairInitMode = static_cast<int>(depthPairInitMode);
    config.checkpointSelectionMode = static_cast<int>(checkpointSelectionMode);
    config.diagnosticTrajectory = diagnosticTrajectory == JNI_TRUE;
    config.diagnosticResumeStep = static_cast<int>(diagnosticResumeStep);
    config.diagnosticCheckpointInterval =
        static_cast<int>(diagnosticCheckpointInterval);
    config.nicopediaLearningRateSchedule =
        static_cast<int>(nicopediaLearningRateSchedule);
    config.nicopediaDecayStartStep = static_cast<int>(nicopediaDecayStartStep);
    config.nicopediaDecayEndStep = static_cast<int>(nicopediaDecayEndStep);
    config.nicopediaScheduleTotalSteps =
        static_cast<int>(nicopediaScheduleTotalSteps);
    config.nicopediaTargetLearningRate = nicopediaTargetLearningRate;
    config.nicopediaExperimentFork = nicopediaExperimentFork == JNI_TRUE;
    config.nicopediaParentLearningRate = nicopediaParentLearningRate;
    config.nicopediaOptimizer = static_cast<int>(nicopediaOptimizer);
    config.attentionGate = static_cast<int>(attentionGate);
    config.nicopediaMuonLearningRate = nicopediaMuonLearningRate;
    config.nicopediaMuonMomentum = nicopediaMuonMomentum;
    config.nicopediaMuonNsSteps = static_cast<int>(nicopediaMuonNsSteps);
    config.nicopediaMuonNesterov = nicopediaMuonNesterov == JNI_TRUE;
    if (diagnosticCheckpointDir != nullptr) {
        const char* chars = env->GetStringUTFChars(diagnosticCheckpointDir, nullptr);
        if (chars != nullptr) {
            config.diagnosticCheckpointDir = chars;
            env->ReleaseStringUTFChars(diagnosticCheckpointDir, chars);
        }
    }

    try {
        const auto report = phonelm::TrainingEngine::run(
            static_cast<phonelm::ExecutionMode>(executionMode), config, gStopRequested, sink);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        std::string detail = std::string("native mode exception: ") + exception.what();
        const std::string phase = progressField(lastProgressMessage, "phase");
        if (!phase.empty()) detail += "\nnative_last_progress=" + phase;
        const auto report = failedReport(detail);
        sink(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = failedReport("unknown native mode exception");
        sink(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunNicopediaDivergenceLocalization(
    JNIEnv* env,
    jobject /* receiver */,
    jstring checkpointPath,
    jlong seed,
    jint layers,
    jstring tapScope,
    jint diagnosticLayerIndex) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    beginNativeCall();

    std::string checkpoint, scopeString;
    if (checkpointPath) {
        const char* chars = env->GetStringUTFChars(checkpointPath, nullptr);
        if (chars) { checkpoint = chars; env->ReleaseStringUTFChars(checkpointPath, chars); }
    }
    if (tapScope) {
        const char* chars = env->GetStringUTFChars(tapScope, nullptr);
        if (chars) { scopeString = chars; env->ReleaseStringUTFChars(tapScope, chars); }
    }
    if (scopeString.empty()) scopeString = "NONE";
    if (checkpoint.empty()) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_DIVERGENCE_LOCALIZATION\nstatus=FAILED\n"
            "failure_classification=CHECKPOINT_UNAVAILABLE\n"
            "error=checkpoint_path_required\n");
    }

    phonelm::tiny_lm::Config config;
    config.vocabularySize = 256;
    config.tokens = 32;
    config.dimension = 16;
    config.feedForwardDimension = 32;
    config.numLayers = static_cast<uint32_t>(layers > 0 ? layers : 6);
    config.numHeads = 2;
    phonelm::nicopedia_gen::GenerateConfig generateConfig;
    generateConfig.samplingSeed = static_cast<std::uint64_t>(seed);
    generateConfig.diagnosticTapScope = scopeString;
    generateConfig.diagnosticLayerIndex =
        diagnosticLayerIndex >= 0 ? static_cast<uint32_t>(diagnosticLayerIndex)
                                  : 0xffffffffu;

    auto sink = [&](const std::string& message) { logcat(message); };
    try {
        const auto report = phonelm::qnn::runNicopediaHtpDivergenceLocalization(
            config, checkpoint, generateConfig, sink);
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("NICOPEDIA_HTP_DIVERGENCE_LOCALIZATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string("NICOPEDIA_HTP_DIVERGENCE_LOCALIZATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunNicopediaGenerate(
    JNIEnv* env,
    jobject /* receiver */,
    jstring checkpointPath,
    jstring promptPath,
    jlong seed,
    jint layers,
    jint heads,
    jint tokens,
    jint vocabulary,
    jint dimension,
    jint feedForwardDimension,
    jint attentionGate,
    jint maxNewBytes,
    jstring generateMode,
    jfloat temperature,
    jint topK,
    jlong samplingSeed,
    jstring gatePolicy,
    jint htpGraphPrecisionMode,
    jint htpGraphPrecisionCompensation,
    jint htpGraphWeightsPacking,
    jint htpGraphAdvancedActivationFusion,
    jint htpContextGraphSplitting,
    jboolean htpNativeTensorFp16) {
    resetGenerationProgress(static_cast<uint32_t>(maxNewBytes > 0 ? maxNewBytes : 64));
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    beginNativeCall();

    std::string checkpoint, prompt, modeString, policyString;
    if (checkpointPath) {
        const char* chars = env->GetStringUTFChars(checkpointPath, nullptr);
        if (chars) { checkpoint = chars; env->ReleaseStringUTFChars(checkpointPath, chars); }
    }
    if (promptPath) {
        const char* chars = env->GetStringUTFChars(promptPath, nullptr);
        if (chars) { prompt = chars; env->ReleaseStringUTFChars(promptPath, chars); }
    }
    if (generateMode) {
        const char* chars = env->GetStringUTFChars(generateMode, nullptr);
        if (chars) { modeString = chars; env->ReleaseStringUTFChars(generateMode, chars); }
    }
    if (gatePolicy) {
        const char* chars = env->GetStringUTFChars(gatePolicy, nullptr);
        if (chars) { policyString = chars; env->ReleaseStringUTFChars(gatePolicy, chars); }
    }
    if (policyString.empty()) policyString = "legacy";
    if (checkpoint.empty()) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
            "failure_classification=CHECKPOINT_UNAVAILABLE\n"
            "error=checkpoint_path_required\n");
    }
    if (prompt.empty()) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
            "failure_classification=PROMPT_EMPTY\n"
            "error=prompt_path_required\n");
    }
    if (htpContextGraphSplitting < 0 || htpContextGraphSplitting > 2) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
            "failure_classification=APP_CONFIGURATION_VALIDATION\n"
            "error=phonelm.htp_context_graph_splitting must be 0, 1 or 2\n");
    }

    if (tokens < 1 || tokens > 256 || layers < 1 || layers > 128 ||
        heads < 1 || heads > 128 || seed < 1 || seed > 99999 ||
        maxNewBytes < 1 || maxNewBytes > 1024 || samplingSeed < 0) {
        return toJavaString(env, "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                 "failure_classification=APP_CONFIGURATION_VALIDATION\n"
                                 "error=tokens/layers/heads/seed/generation limits are invalid\n");
    }
    phonelm::tiny_lm::Config config;
    if (vocabulary != 256 && vocabulary != 1024) {
        return toJavaString(env, "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                 "failure_classification=APP_CONFIGURATION_VALIDATION\n"
                                 "error=vocabulary_must_be_256_or_1024\n");
    }
    config.vocabularySize = static_cast<uint32_t>(vocabulary);
    config.tokens = static_cast<uint32_t>(tokens);
    if (dimension < 2 || dimension > 256 || dimension % heads != 0 ||
        feedForwardDimension < 2 || feedForwardDimension > 1024 ||
        topK < 1 || topK > vocabulary) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
            "failure_classification=APP_CONFIGURATION_VALIDATION\n"
            "error=dimension/feed_forward_dimension out of supported range\n");
    }
    config.dimension = static_cast<uint32_t>(dimension);
    config.feedForwardDimension = static_cast<uint32_t>(feedForwardDimension);
    config.numLayers = static_cast<uint32_t>(layers);
    config.numHeads = static_cast<uint32_t>(heads);
    if (attentionGate == 0) {
        config.attentionGate = phonelm::tiny_lm::AttentionGate::NONE;
    } else if (attentionGate == 1) {
        config.attentionGate = phonelm::tiny_lm::AttentionGate::HEADWISE_G1_SIGMOID;
    } else if (attentionGate == 2) {
        config.attentionGate =
            phonelm::tiny_lm::AttentionGate::HEADWISE_G1_SCALE2_IDENTITY;
    } else if (attentionGate == 3) {
        config.attentionGate = phonelm::tiny_lm::AttentionGate::FIXED_HALF;
    } else {
        return toJavaString(env, "NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                 "failure_classification=APP_CONFIGURATION_VALIDATION\n"
                                 "error=attention_gate_identity_invalid\n");
    }
    phonelm::TrainingConfig trainingConfig;
    trainingConfig.seed = static_cast<std::uint64_t>(seed);
    trainingConfig.epochs = static_cast<int>(config.numLayers);
    trainingConfig.measuredSteps = heads;
    trainingConfig.steps = maxNewBytes;
    phonelm::nicopedia_gen::GenerateConfig generateConfig;
    generateConfig.maxNewBytes =
        static_cast<uint32_t>(maxNewBytes);
    generateConfig.greedy = modeString != "sample";
    generateConfig.temperature = temperature;
    generateConfig.topK = static_cast<uint32_t>(topK);
    generateConfig.samplingSeed = static_cast<std::uint64_t>(samplingSeed);
    generateConfig.gatePolicy = policyString;
    generateConfig.htpGraphPrecisionMode =
        htpGraphPrecisionMode > 0 ? static_cast<uint32_t>(htpGraphPrecisionMode)
                                  : 0;
    generateConfig.htpGraphPrecisionCompensation =
        htpGraphPrecisionCompensation > 0
            ? static_cast<uint32_t>(htpGraphPrecisionCompensation)
            : 0;
    generateConfig.htpGraphWeightsPacking =
        htpGraphWeightsPacking > 0
            ? static_cast<uint32_t>(htpGraphWeightsPacking)
            : 0;
    generateConfig.htpGraphAdvancedActivationFusion =
        htpGraphAdvancedActivationFusion > 0
            ? static_cast<uint32_t>(htpGraphAdvancedActivationFusion)
            : 0;
    generateConfig.htpContextGraphSplitting =
        static_cast<uint32_t>(htpContextGraphSplitting);
    generateConfig.htpNativeTensorFp16 = htpNativeTensorFp16 == JNI_TRUE;

    auto sink = [&](const std::string& message) {
        observeGenerationProgress(message);
        logcat(message);
    };
    try {
        const auto report = phonelm::qnn::runNicopediaHtpGeneration(
            config, checkpoint, prompt, trainingConfig, generateConfig, sink);
        finishGenerationProgress(report.find("\nstatus=SUCCESS\n") != std::string::npos);
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        finishGenerationProgress(false);
        const auto report = std::string("NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        finishGenerationProgress(false);
        const auto report = std::string("NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeGetNicopediaGenerationProgress(
    JNIEnv* env,
    jobject /* receiver */) {
    std::lock_guard<std::mutex> lock(gGenerationProgressMutex);
    const auto elapsedMs = gGenerationProgress.started.time_since_epoch().count() == 0
        ? 0LL
        : std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - gGenerationProgress.started).count();
    std::ostringstream report;
    report << "NICOPEDIA_GENERATION_PROGRESS\nphase=" << gGenerationProgress.phase
           << "\ngenerated_bytes=" << gGenerationProgress.generatedBytes
           << "\nmax_new_bytes=" << gGenerationProgress.maxNewBytes
           << "\nelapsed_ms=" << elapsedMs
           << "\nqnn_execute_attempts=" << gGenerationProgress.qnnExecuteAttempts
           << "\nqnn_execute_successes=" << gGenerationProgress.qnnExecuteSuccesses
           << "\nqnn_execute_failures=" << gGenerationProgress.qnnExecuteFailures
           << "\ncpu_fallback=" << (gGenerationProgress.cpuFallback ? "true" : "false")
           << "\nfinite=" << (gGenerationProgress.finite ? "true" : "false")
           << "\ngenerated_hex=" << gGenerationProgress.generatedHex << '\n';
    return toJavaString(env, report.str());
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeSafeUtf8Display(
    JNIEnv* env,
    jobject /* receiver */,
    jbyteArray bytes) {
    if (!bytes) return env->NewByteArray(0);
    const jsize size = env->GetArrayLength(bytes);
    std::vector<uint8_t> input(static_cast<size_t>(size));
    if (size > 0) {
        env->GetByteArrayRegion(bytes, 0, size,
                                reinterpret_cast<jbyte*>(input.data()));
        if (env->ExceptionCheck()) return nullptr;
    }
    const std::string display = phonelm::nicopedia_gen::safeUtf8Display(input);
    jbyteArray result = env->NewByteArray(static_cast<jsize>(display.size()));
    if (!result || display.empty()) return result;
    env->SetByteArrayRegion(result, 0, static_cast<jsize>(display.size()),
                            reinterpret_cast<const jbyte*>(display.data()));
    return result;
}

// ---------------------------------------------------------------------------
// Prepared generation engine (process-local warm reuse).  The prepare/run/
// release triple maps 1:1 onto the Kotlin PreparedGenerationEngine.  The
// gRunning flag is NOT taken by prepare (it must not block or be blocked by
// other native work); run takes it exactly like the cold generation path.
// ---------------------------------------------------------------------------

std::string jstringToStd(JNIEnv* env, jstring value) {
    if (!value) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (!chars) return {};
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    return result;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativePrepareNicopediaGeneration(
    JNIEnv* env,
    jobject /* receiver */,
    jstring checkpointPath,
    jlong checkpointFileBytes,
    jlong checkpointModifiedMs,
    jint vocabulary,
    jint tokens,
    jint dimension,
    jint feedForwardDimension,
    jint layers,
    jint heads,
    jlong seed,
    jint checkpointStep,
    jstring tokenizerKind,
    jstring tokenizerHash,
    jstring parameterHash,
    jint attentionGate,
    jint htpGraphPrecisionMode,
    jint htpGraphPrecisionCompensation,
    jint htpGraphWeightsPacking,
    jint htpGraphAdvancedActivationFusion,
    jint htpContextGraphSplitting,
    jboolean htpNativeTensorFp16,
    jobject errorOut) {
    phonelm::qnn::PreparedGenerationKey key;
    key.checkpointPath = jstringToStd(env, checkpointPath);
    key.checkpointFileBytes = static_cast<std::uint64_t>(checkpointFileBytes);
    key.checkpointModifiedMs = static_cast<std::int64_t>(checkpointModifiedMs);
    key.vocabulary = static_cast<std::uint32_t>(vocabulary);
    key.tokens = static_cast<std::uint32_t>(tokens);
    key.dimension = static_cast<std::uint32_t>(dimension);
    key.feedForward = static_cast<std::uint32_t>(feedForwardDimension);
    key.layers = static_cast<std::uint32_t>(layers);
    key.heads = static_cast<std::uint32_t>(heads);
    key.seed = static_cast<std::uint32_t>(seed);
    key.step = static_cast<std::uint32_t>(checkpointStep);
    key.tokenizerKind = jstringToStd(env, tokenizerKind);
    key.tokenizerHash = jstringToStd(env, tokenizerHash);
    key.parameterHash = jstringToStd(env, parameterHash);
    key.attentionGate = static_cast<std::uint32_t>(attentionGate);
    key.htpGraphPrecisionMode = static_cast<std::uint32_t>(htpGraphPrecisionMode);
    key.htpGraphPrecisionCompensation =
        static_cast<std::uint32_t>(htpGraphPrecisionCompensation);
    key.htpGraphWeightsPacking = static_cast<std::uint32_t>(htpGraphWeightsPacking);
    key.htpGraphAdvancedActivationFusion =
        static_cast<std::uint32_t>(htpGraphAdvancedActivationFusion);
    key.htpContextGraphSplitting =
        static_cast<std::uint32_t>(htpContextGraphSplitting);
    key.htpNativeTensorFp16 = htpNativeTensorFp16 == JNI_TRUE;
    if (key.checkpointPath.empty()) return 0;
    std::string error;
    const auto appendError = [&](const std::string& message) {
        if (!errorOut) return;
        jclass stringClass = env->GetObjectClass(errorOut);
        if (!stringClass) return;
        const jmethodID append = env->GetMethodID(
            stringClass, "append", "(Ljava/lang/String;)Ljava/lang/StringBuilder;");
        env->DeleteLocalRef(stringClass);
        if (!append) return;
        const jstring value = env->NewStringUTF(message.c_str());
        if (!value) { if (env->ExceptionCheck()) env->ExceptionClear(); return; }
        const auto result = env->CallObjectMethod(errorOut, append, value);
        if (result) env->DeleteLocalRef(result);
        env->DeleteLocalRef(value);
        if (env->ExceptionCheck()) env->ExceptionClear();
    };
    try {
        const auto handle = phonelm::qnn::prepareNicopediaGeneration(
            key, {}, error);
        if (!handle && error.empty()) error = "prepare failed without a reason";
        if (!handle) {
            appendError(error);
            logcat("prepared generation prepare failed: " + error);
        }
        return reinterpret_cast<jlong>(handle);
    } catch (const std::exception& exception) {
        appendError(std::string("exception: ") + exception.what());
        logcat(std::string("prepared generation prepare exception: ") +
               exception.what());
        return 0;
    } catch (...) {
        appendError("unknown exception");
        logcat("prepared generation prepare unknown exception");
        return 0;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunPreparedNicopediaGeneration(
    JNIEnv* env,
    jobject /* receiver */,
    jlong handle,
    jstring promptPath,
    jint maxNewBytes,
    jstring generateMode,
    jfloat temperature,
    jint topK,
    jlong samplingSeed) {
    resetGenerationProgress(static_cast<uint32_t>(maxNewBytes > 0 ? maxNewBytes : 64));
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    beginNativeCall();
    phonelm::nicopedia_gen::GenerateConfig generateConfig;
    generateConfig.maxNewBytes = static_cast<std::uint32_t>(
        maxNewBytes > 0 && maxNewBytes <= 1024 ? maxNewBytes : 64);
    generateConfig.greedy = jstringToStd(env, generateMode) != "sample";
    generateConfig.temperature = temperature;
    generateConfig.topK = static_cast<std::uint32_t>(topK);
    generateConfig.samplingSeed = static_cast<std::uint64_t>(samplingSeed);
    generateConfig.gatePolicy = "htp-native";
    auto sink = [&](const std::string& message) {
        observeGenerationProgress(message);
        logcat(message);
    };
    try {
        const auto report = phonelm::qnn::runPreparedNicopediaGeneration(
            reinterpret_cast<phonelm::qnn::PreparedGenerationHandle>(handle),
            jstringToStd(env, promptPath), generateConfig, sink);
        finishGenerationProgress(report.find("\nstatus=SUCCESS\n") != std::string::npos);
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        finishGenerationProgress(false);
        const auto report = std::string("NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        finishGenerationProgress(false);
        const auto report = std::string("NICOPEDIA_HTP_GENERATION\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeReleaseNicopediaGeneration(
    JNIEnv* /* env */,
    jobject /* receiver */,
    jlong handle) {
    try {
        phonelm::qnn::releaseNicopediaGeneration(
            reinterpret_cast<phonelm::qnn::PreparedGenerationHandle>(handle));
    } catch (...) {
        // Release never throws through the JNI boundary.
    }
}

// HTP-native held-out evaluation: loads the fixed checkpoint step from the
// app-private directory (NPRTCKPTV1 or NPRTCKPTV2) together with
// validation.bin / development.bin caches and teacher-forces them through
// the HTP forward graph, using the new NICOPEDIA_EVAL execution mode.
extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunNicopediaEvaluate(
    JNIEnv* env,
    jobject /* receiver */,
    jstring checkpointDir,
    jlong seed,
    jint layers,
    jint heads,
    jint tokens,
    jint vocabulary,
    jint dimension,
    jint feedForwardDimension,
    jint attentionGate,
    jint checkpointStep,
    jint validationChunks,
    jint developmentChunks) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    beginNativeCall();

    std::string dir;
    if (checkpointDir) {
        const char* chars = env->GetStringUTFChars(checkpointDir, nullptr);
        if (chars) { dir = chars; env->ReleaseStringUTFChars(checkpointDir, chars); }
    }
    if (dir.empty()) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
            "failure_classification=APP_CONFIGURATION_VALIDATION\n"
            "error=checkpoint_dir_required\n");
    }
    if (dimension < 2 || dimension > 256 || dimension % 2 != 0 ||
        feedForwardDimension < 2 || feedForwardDimension > 1024) {
        return toJavaString(
            env,
            "NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
            "failure_classification=APP_CONFIGURATION_VALIDATION\n"
            "error=dimension/feed_forward_dimension out of supported range\n");
    }
    // 256 is the cache context range max; out-of-range falls back to the
    // legacy T=32.
    if (tokens < 1 || tokens > 256) tokens = 32;
    phonelm::TrainingConfig config;
    config.seed = static_cast<std::uint64_t>(seed);
    config.epochs = layers > 0 ? layers : 6;
    config.measuredSteps = heads > 0 ? heads : 2;
    config.dimension = dimension;
    config.feedForwardDimension = feedForwardDimension;
    config.sampleCount = tokens;
    if (vocabulary != 256 && vocabulary != 1024) {
        return toJavaString(env, "NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
                                 "failure_classification=APP_CONFIGURATION_VALIDATION\n"
                                 "error=vocabulary_must_be_256_or_1024\n");
    }
    config.outputDimension = vocabulary;
    if (attentionGate != 0 && attentionGate != 1 && attentionGate != 2 && attentionGate != 3) {
        return toJavaString(env, "NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
                                 "failure_classification=APP_CONFIGURATION_VALIDATION\n"
                                 "error=attention_gate_identity_invalid\n");
    }
    config.attentionGate = attentionGate;
    config.diagnosticResumeStep = checkpointStep;
    config.steps = validationChunks > 0 ? validationChunks : 8192;
    config.batchSize = developmentChunks > 0 ? developmentChunks : 16384;
    config.diagnosticCheckpointDir = dir;
    auto sink = [&](const std::string& message) { logcat(message); };
    try {
        const auto report = phonelm::TrainingEngine::run(
            phonelm::ExecutionMode::QNN_HTP_TINY_LANGUAGE_MODEL_NICOPEDIA_EVAL,
            config, gStopRequested, sink);
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what();
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string("NICOPEDIA_HTP_EVAL\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\n"
                                        "error=unknown");
        logcat(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunNicopediaOneUpdateProbe(
    JNIEnv* env,
    jobject /* receiver */,
    jstring cacheDir,
    jlong seed,
    jint layers,
    jint heads,
    jint tokens,
    jint dimension,
    jint feedForwardDimension,
    jint batchSize,
    jfloat learningRate,
    jobject progressCallback) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    beginNativeCall();

    std::string directory;
    if (cacheDir != nullptr) {
        const char* chars = env->GetStringUTFChars(cacheDir, nullptr);
        if (chars != nullptr) {
            directory = chars;
            env->ReleaseStringUTFChars(cacheDir, chars);
        }
    }
    jmethodID progressMethod = nullptr;
    if (progressCallback != nullptr) {
        jclass callbackClass = env->GetObjectClass(progressCallback);
        if (callbackClass != nullptr) {
            progressMethod = env->GetMethodID(
                callbackClass, "onNativeProgress", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(callbackClass);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            progressMethod = nullptr;
        }
    }
    bool callbackEnabled = progressCallback != nullptr && progressMethod != nullptr;
    auto sink = [&](const std::string& message) {
        logcat(message);
        if (!callbackEnabled) return;
        jstring javaMessage = toJavaString(env, message);
        if (javaMessage == nullptr) {
            callbackEnabled = false;
            return;
        }
        env->CallVoidMethod(progressCallback, progressMethod, javaMessage);
        env->DeleteLocalRef(javaMessage);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            callbackEnabled = false;
            logcat("progress_callback_error=true");
        }
    };

    if (directory.empty()) {
        return toJavaString(
            env,
            "NICOPEDIA_DFFN_PROBE\ntest=nicopedia_dffn_one_update\n"
            "status=FAILED\nphase=configuration\n"
            "error=cache_path_required\nqnn_return_code_success=false\n"
            "output_tensors_finite=false\ncpu_fallback=false\nnan_detected=false\n"
            "inf_detected=false\ngraph_execute_count=0\n"
            "api_trace_graph_execute_attempt_count=0\n"
            "api_trace_graph_execute_success_count=0\n"
            "api_trace_graph_execute_failure_count=0\n"
            "api_trace_last_qnn_result=-1\napi_trace_effective_result=-1\n"
            "api_trace_cpu_backend_initialized=false\n"
            "api_trace_fallback_attempted=false\n"
            "api_trace_fallback_succeeded=false\n");
    }
    if (tokens < 8 || tokens > 256 || dimension < 2 || dimension > 256 ||
        (dimension % 2) != 0 || feedForwardDimension < 2 ||
        feedForwardDimension > 1024 || layers < 1 || heads < 1 ||
        batchSize < 1 || !std::isfinite(learningRate) || learningRate <= 0.0f) {
        return toJavaString(
            env,
            "NICOPEDIA_DFFN_PROBE\ntest=nicopedia_dffn_one_update\n"
            "status=FAILED\nphase=configuration\n"
            "error=probe_configuration_invalid\nqnn_return_code_success=false\n"
            "output_tensors_finite=false\ncpu_fallback=false\nnan_detected=false\n"
            "inf_detected=false\ngraph_execute_count=0\n"
            "api_trace_graph_execute_attempt_count=0\n"
            "api_trace_graph_execute_success_count=0\n"
            "api_trace_graph_execute_failure_count=0\n"
            "api_trace_last_qnn_result=-1\napi_trace_effective_result=-1\n"
            "api_trace_cpu_backend_initialized=false\n"
            "api_trace_fallback_attempted=false\n"
            "api_trace_fallback_succeeded=false\n");
    }
    phonelm::tiny_lm::Config config;
    config.vocabularySize = 256;
    config.tokens = static_cast<std::uint32_t>(tokens);
    config.dimension = static_cast<std::uint32_t>(dimension);
    config.feedForwardDimension = static_cast<std::uint32_t>(feedForwardDimension);
    config.numLayers = static_cast<std::uint32_t>(layers);
    config.numHeads = static_cast<std::uint32_t>(heads);
    phonelm::TrainingConfig trainingConfig;
    trainingConfig.seed = static_cast<std::uint64_t>(seed);
    trainingConfig.batchSize = static_cast<int>(batchSize);
    trainingConfig.learningRate = learningRate;
    trainingConfig.sampleCount = tokens;
    trainingConfig.epochs = layers;
    trainingConfig.measuredSteps = heads;
    trainingConfig.steps = 1;
    trainingConfig.diagnosticCheckpointDir = directory;
    try {
        const auto report = phonelm::qnn::runNicopediaHtpOneUpdateProbe(
            config, trainingConfig, sink, &gStopRequested);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string(
            "NICOPEDIA_DFFN_PROBE\ntest=nicopedia_dffn_one_update\n"
            "status=FAILED\nphase=exception\nqnn_return_code_success=false\n"
            "output_tensors_finite=false\ncpu_fallback=false\n") +
            "error=" + exception.what();
        sink(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string(
            "NICOPEDIA_DFFN_PROBE\ntest=nicopedia_dffn_one_update\n"
            "status=FAILED\nphase=exception\nqnn_return_code_success=false\n"
            "output_tensors_finite=false\ncpu_fallback=false\n"
            "error=unknown");
        sink(report);
        return toJavaString(env, report);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeReplayFirstNonfiniteCheckpoint(
    JNIEnv* env,
    jobject /* receiver */,
    jbyteArray payload,
    jint repeatCount,
    jint tapSet) {
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return toJavaString(env, failedReport("a benchmark is already running"));
    }
    RunningGuard guard;
    if (payload == nullptr) {
        return toJavaString(
            env,
            "FIRST_NONFINITE_REPLAY\nstatus=FAILED\n"
            "failure_classification=CHECKPOINT_UNAVAILABLE\n"
            "error=null_checkpoint_payload\n");
    }
    const jsize length = env->GetArrayLength(payload);
    std::vector<std::uint8_t> bytes(static_cast<size_t>(length));
    if (length > 0) {
        env->GetByteArrayRegion(
            payload, 0, length, reinterpret_cast<jbyte*>(bytes.data()));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return toJavaString(
                env,
                "FIRST_NONFINITE_REPLAY\nstatus=FAILED\n"
                "failure_classification=CHECKPOINT_DECODE\n"
                "error=jni_payload_copy_failed\n");
        }
    }
    if (tapSet < static_cast<jint>(
                     phonelm::qnn::TinyTransformerTrainingTapSet::NONE) ||
        tapSet > static_cast<jint>(
                     phonelm::qnn::TinyTransformerTrainingTapSet::ALL_INTERNAL)) {
        return toJavaString(
            env,
            "FIRST_NONFINITE_REPLAY\nstatus=FAILED\n"
            "failure_classification=APP_CONFIGURATION_VALIDATION\n"
            "error=invalid_tap_set\n");
    }
    try {
        return toJavaString(
            env,
            phonelm::qnn::replayFirstNonfiniteCheckpoint(
                bytes, static_cast<std::uint32_t>(repeatCount),
                static_cast<phonelm::qnn::TinyTransformerTrainingTapSet>(tapSet)));
    } catch (const std::exception& exception) {
        return toJavaString(
            env,
            failedReport(std::string("checkpoint replay exception: ") +
                         exception.what()));
    } catch (...) {
        return toJavaString(
            env, failedReport("unknown checkpoint replay exception"));
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRequestStop(
    JNIEnv* /* env */, jobject /* receiver */) {
    {
        std::lock_guard<std::mutex> lock(gStopStateMutex);
        if (gNativeCallEntered) {
            gStopRequested.store(true, std::memory_order_release);
        } else {
            // Preserve a stop that races the JNI entry.  The Android backend
            // explicitly clears this flag when it cancels before entering JNI.
            gPendingStop = true;
        }
    }
    logcat("stop_requested=true");
}

extern "C" JNIEXPORT void JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeClearStop(
    JNIEnv* /* env */, jobject /* receiver */) {
    std::lock_guard<std::mutex> lock(gStopStateMutex);
    if (!gRunning.load(std::memory_order_acquire) && !gNativeCallEntered) {
        gPendingStop = false;
        gStopRequested.store(false, std::memory_order_release);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_yuubinnkyoku_phonelm_NativeBridge_nativeRunLoss1cHeadlessCapture(
    JNIEnv* env, jobject /* receiver */, jstring outputRoot, jstring outputName) {
#if defined(NDEBUG)
    // Debug/instrumentation-only entry: no capture path exists in a release
    // build.
    (void)outputRoot; (void)outputName;
    const auto report = std::string("LOSS1C_HEADLESS_CAPTURE\nstatus=FAILED\n"
                                    "failure_classification=DEBUG_ONLY\n"
                                    "error=LOSS1C_HEADLESS_DEBUG_ONLY\n");
    logcat(report);
    return toJavaString(env, report);
#else
    bool expected = false;
    if (!gRunning.compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel))
        return toJavaString(env, failedReport("a benchmark is already running"));
    RunningGuard guard;
    beginNativeCall();
    try {
        if (outputRoot == nullptr || outputName == nullptr)
            return toJavaString(env, "LOSS1C_HEADLESS_CAPTURE\nstatus=FAILED\n"
                                     "failure_classification=OUTPUT_PATH\n"
                                     "error=LOSS1C_OUTPUT_PATH_REJECTED\n"
                                     "reason=JNI_NULL_ARG\n");
        std::string root;
        std::string name;
        {
            const char* chars = env->GetStringUTFChars(outputRoot, nullptr);
            if (chars == nullptr)
                return toJavaString(env, failedReport("output root is null"));
            root = chars;
            env->ReleaseStringUTFChars(outputRoot, chars);
        }
        {
            const char* chars = env->GetStringUTFChars(outputName, nullptr);
            if (chars == nullptr)
                return toJavaString(env, failedReport("output name is null"));
            name = chars;
            env->ReleaseStringUTFChars(outputName, chars);
        }
        const auto report = phonelm::loss1c::runHeadlessCapture(root, name);
        logcat(report);
        return toJavaString(env, report);
    } catch (const std::exception& exception) {
        const auto report = std::string("LOSS1C_HEADLESS_CAPTURE\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=") +
                            exception.what() + "\n";
        logcat(report);
        return toJavaString(env, report);
    } catch (...) {
        const auto report = std::string("LOSS1C_HEADLESS_CAPTURE\nstatus=FAILED\n"
                                        "failure_classification=JNI_EXCEPTION\nerror=unknown\n");
        logcat(report);
        return toJavaString(env, report);
    }
#endif
}

JNIEXPORT jint JNI_OnLoad(JavaVM* /* vm */, void* /* reserved */) {
    logcat("jni_on_load=true");
    return JNI_VERSION_1_6;
}
