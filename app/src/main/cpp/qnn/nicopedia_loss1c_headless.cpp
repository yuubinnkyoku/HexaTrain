// SPDX-License-Identifier: Apache-2.0
// loss-1c headless fixed synthetic QNN HTP backward -> HVX 8-worker capture.
#include "nicopedia_loss1c_headless.h"

#include "../nicopedia_hvx_muon.h"
#include "../nicopedia_loss1c_capture.h"
#include "../nicopedia_muon_boundary.h"
#include "../nicopedia_muon_optimizer.h"
#include "../tiny_language_model_cpu.h"
#include "qnn_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace phonelm::loss1c {
namespace {

using tiny_lm::AttentionGate;
using tiny_lm::Config;
namespace boundary = phonelm::nicopedia_muon_boundary;
using boundary::BackendResult;
using boundary::State;
using boundary::StepOutcome;
using qnn::QnnBackendKind;
using qnn::Runtime;
using qnn::RuntimeOptions;
using qnn::TinyTransformerParameters;
using qnn::TinyTransformerTrainingOutputs;

constexpr std::uint32_t kSeed = 1;
constexpr std::uint32_t kStreamX0 = 20270102u;
constexpr std::uint32_t kLcgMultiplier = 1664525u;
constexpr std::uint32_t kLcgIncrement = 1013904223u;
constexpr std::uint32_t kTokensPerExample = 33;
constexpr std::uint32_t kInputTokens = 32;
constexpr std::uint32_t kTargetTokens = 32;
constexpr std::uint32_t kBatchSize = 8;
constexpr std::uint32_t kSteps = 2;
constexpr float kMuonLr = 0.005f;
constexpr float kAuxAdamLr = 0.0022f;
constexpr float kMomentum = 0.95f;
constexpr bool kNesterov = true;
constexpr std::uint32_t kNsSteps = 5;

Config productionConfig() {
  Config config;
  config.vocabularySize = 1024;
  config.tokens = kInputTokens;
  config.dimension = 64;
  config.feedForwardDimension = 128;
  config.epsilon = 1e-5f;
  config.numLayers = 19;
  config.numHeads = 2;
  config.attentionGate = AttentionGate::HEADWISE_G1_SIGMOID;
  return config;
}

struct Stream {
  std::uint32_t x = kStreamX0;
  std::uint32_t next() {
    x = kLcgMultiplier * x + kLcgIncrement;
    return x >> 22;
  }
};

struct Example {
  std::vector<std::uint32_t> input;
  std::vector<std::uint32_t> target;
};

std::vector<Example> makeBatch(Stream& stream, std::uint32_t exampleCount) {
  std::vector<Example> examples;
  examples.reserve(exampleCount);
  for (std::uint32_t e = 0; e < exampleCount; ++e) {
    std::vector<std::uint32_t> tokens(kTokensPerExample);
    for (std::uint32_t i = 0; i < kTokensPerExample; ++i) tokens[i] = stream.next();
    Example example;
    example.input.assign(tokens.begin(), tokens.begin() + kInputTokens);
    example.target.assign(tokens.begin() + 1, tokens.begin() + 1 + kTargetTokens);
    examples.push_back(std::move(example));
  }
  return examples;
}

TinyTransformerParameters zerosLike(const TinyTransformerParameters& source) {
  TinyTransformerParameters out = source;
  for (const auto& info : tiny_lm::parameterRegistry(out)) {
    auto* values = const_cast<std::vector<float>*>(info.values);
    std::fill(values->begin(), values->end(), 0.0f);
  }
  return out;
}

bool allFinite(const std::vector<float>& values) {
  for (const float v : values)
    if (!std::isfinite(v)) return false;
  return true;
}

bool allFiniteParams(const TinyTransformerParameters& parameters) {
  for (const auto& info : tiny_lm::parameterRegistry(parameters))
    if (!allFinite(*info.values)) return false;
  return true;
}

void addScaled(TinyTransformerParameters& destination,
               const TinyTransformerParameters& source, float scale) {
  const auto d = tiny_lm::parameterRegistry(destination);
  const auto s = tiny_lm::parameterRegistry(source);
  for (std::size_t i = 0; i < d.size() && i < s.size(); ++i) {
    auto& dest = *const_cast<std::vector<float>*>(d[i].values);
    const auto& src = *s[i].values;
    for (std::size_t j = 0; j < dest.size() && j < src.size(); ++j) dest[j] += src[j] * scale;
  }
}

std::string failReport(const std::string& classification, const std::string& error) {
  std::ostringstream out;
  out << "LOSS1C_HEADLESS_CAPTURE\nstatus=FAILED\nfailure_classification=" << classification
      << "\nerror=" << error << "\n";
  return out.str();
}

}  // namespace

std::string runHeadlessCapture(const std::string& outputRoot,
                               const std::string& outputName) {
#if defined(NDEBUG)
  // Debug/instrumentation-only entry: never available in a release build.
  (void)outputRoot; (void)outputName;
  return failReport("DEBUG_ONLY", "LOSS1C_HEADLESS_DEBUG_ONLY");
#else
  const Config config = productionConfig();
  std::string error;
  if (outputRoot.empty()) {
    const auto report = failReport("OUTPUT_PATH", "LOSS1C_OUTPUT_PATH_REJECTED");
    return report + "reason=ANCHOR_NOT_APPROVED\n";
  }
  if (!tiny_lm::validateConfig(config, &error))
    return failReport("CONFIG", error);

  Loss1cCapture capture;
  std::string reason;
  // outputRoot is the trusted app-private dataDir anchor (approved package
  // root); the capture root is the fixed no_backup/loss1c child under it.
  if (!capture.initialize(outputRoot, outputName, kMarker, /*deviceMode=*/true, &reason)) {
    const auto report = failReport("OUTPUT_PATH", "LOSS1C_OUTPUT_PATH_REJECTED");
    return report + "reason=" + (reason.empty() ? std::string("OUTPUT_PATH") : reason) + "\n";
  }

  Runtime runtime;
  RuntimeOptions options;
  options.captureQnnCallback = false;
  options.qnnLogLevel = 2;
  runtime.setOptions(options);
  if (!runtime.initialize(QnnBackendKind::HTP, error))
    return failReport("QNN_INIT", error);
  if (!runtime.prepareTinyTransformerTraining(
          config.tokens, config.dimension, config.feedForwardDimension,
          config.epsilon, /*diagnosticOutputs=*/true, error,
          config.vocabularySize, qnn::TinyTransformerTrainingVariant::FULL,
          qnn::TinyTransformerTrainingTapSet::NONE, config.numLayers,
          config.numHeads, static_cast<std::uint32_t>(config.attentionGate)))
    return failReport("QNN_PREPARE", error);

  State state;
  state.parameters = tiny_lm::initialParameters(config, kSeed);
  state.momentum = zerosLike(state.parameters);
  state.adamM = zerosLike(state.parameters);
  state.adamV = zerosLike(state.parameters);
  if (!allFiniteParams(state.parameters))
    return failReport("INITIAL_STATE", "INITIAL_PARAMETERS_NONFINITE");

  // Expected diagnostic APP_READ sizes under the selected flags
  // (diagnosticOutputs=true, FULL, NONE taps, minimalGenerationOutputs=false).
  const std::size_t kLogitsSize = std::size_t(config.tokens) * config.vocabularySize;
  const std::size_t kOutputSize = std::size_t(config.tokens) * config.dimension;
  const std::size_t kGateSize = std::size_t(config.tokens) * config.numHeads;

  Stream stream;
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    const auto batch = makeBatch(stream, kBatchSize);
    QnnStatus qs;
    qs.prepared = true;
    qs.backend = "QNN_HTP+HVX_W8";
    qs.exampleCount = int(batch.size());
    TinyTransformerParameters gradient = zerosLike(state.parameters);
    double lossSum = 0.0;
    // Every one of the 8 examples must individually succeed; stop at the first
    // failure (execute status, APP_READ validation, registry, sizes, outputs,
    // finiteness) before any accumulation or optimizer dispatch.
    std::string badReason;
    for (std::size_t ei = 0; ei < batch.size(); ++ei) {
      const auto& example = batch[ei];
      const auto input = tiny_lm::oneHot(example.input, config.vocabularySize);
      const auto target = tiny_lm::oneHot(example.target, config.vocabularySize);
      const bool inputFinite = allFinite(input);
      const bool targetFinite = allFinite(target);
      qs.inputFinite = qs.inputFinite && inputFinite;
      qs.targetFinite = qs.targetFinite && targetFinite;
      TinyTransformerTrainingOutputs outputs;
      std::string execError;
      const bool executed = runtime.executeTinyTransformerTraining(
          input, target, state.parameters, 0.0f, outputs, execError);
      const bool appReadOk = executed && outputs.appReadValidated;
      bool lossFinite = false, gradientFinite = false, outputOk = false;
      std::string reason;
      if (!inputFinite || !targetFinite) reason = "QNN_INPUT_NONFINITE";
      else if (!executed) reason = "QNN_EXECUTE_FAILED:" + execError;
      else if (!outputs.appReadValidated) reason = "QNN_APP_READ_NOT_VALIDATED";
      else if (outputs.logits.size() != kLogitsSize ||
               outputs.output.size() != kOutputSize ||
               outputs.probabilities.size() != kLogitsSize ||
               outputs.dLogits.size() != kLogitsSize ||
               outputs.dOutput.size() != kOutputSize ||
               outputs.layerInputGradients.size() != config.numLayers ||
               outputs.attentionGates.size() != config.numLayers)
        reason = "QNN_REQUIRED_OUTPUT_SIZE";
      else if (!allFinite(outputs.output) || !allFinite(outputs.logits) ||
               !allFinite(outputs.probabilities) || !allFinite(outputs.dLogits) ||
               !allFinite(outputs.dOutput))
        reason = "QNN_OUTPUT_NONFINITE";
      else {
        bool structureOk = true;
        for (const auto& v : outputs.layerInputGradients)
          if (v.size() != kOutputSize || !allFinite(v)) structureOk = false;
        for (const auto& v : outputs.attentionGates)
          if (v.size() != kGateSize || !allFinite(v)) structureOk = false;
        if (!structureOk) reason = "QNN_DIAGNOSTIC_OUTPUT_INVALID";
        else if (!boundary::candidateStateValid(state.parameters, outputs.gradients))
          reason = "QNN_GRADIENT_REGISTRY_MISMATCH";
        else {
          lossFinite = std::isfinite(outputs.loss);
          gradientFinite = true;
          outputOk = true;
          if (!lossFinite) reason = "QNN_LOSS_NONFINITE";
        }
      }
      const bool exampleOk = appReadOk && reason.empty() && lossFinite && gradientFinite && outputOk;
      qs.exampleLossFinite.push_back(exampleOk && lossFinite);
      qs.exampleGradientFinite.push_back(exampleOk && gradientFinite);
      qs.exampleOutputFinite.push_back(exampleOk && outputOk);
      if (!exampleOk) {
        qs.executed = false;
        qs.appReadValidated = false;
        badReason = "EXAMPLE_" + std::to_string(ei) + ":" + (reason.empty() ? "FAILED" : reason);
        break;  // stop at first failure: no accumulation, no dispatch
      }
      lossSum += outputs.loss;
      addScaled(gradient, outputs.gradients, 1.0f / float(kBatchSize));
    }
    const bool allExamplesOk = qs.exampleLossFinite.size() == batch.size() &&
                               qs.exampleGradientFinite.size() == batch.size() &&
                               qs.exampleOutputFinite.size() == batch.size() && badReason.empty();
    qs.executed = allExamplesOk;
    qs.appReadValidated = allExamplesOk;
    const float loss = float(lossSum / double(kBatchSize));
    qs.batchLossFinite = allExamplesOk && std::isfinite(loss);
    qs.batchGradientFinite = allExamplesOk && allFiniteParams(gradient);
    qs.parametersFinite = allFiniteParams(state.parameters);
    qs.updatedStateFinite = qs.batchGradientFinite && qs.parametersFinite;

    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = kMuonLr;
    updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
    updateConfig.momentum = kMomentum;
    updateConfig.nesterov = kNesterov;
    updateConfig.nsSteps = kNsSteps;
    updateConfig.optimizerStep = step;
    std::vector<std::uint32_t> batchIds;
    for (std::uint32_t b = 0; b < kBatchSize; ++b) batchIds.push_back((step - 1) * kBatchSize + b);

    HvxStatus hs;
    auto dispatch = [&](const State& s, const TinyTransformerParameters& g,
                        const phonelm::nicopedia_muon::Config& c) {
      BackendResult result;
      if (!allExamplesOk || !qs.batchLossFinite || !qs.batchGradientFinite) {
        result.earlyFailure = true;
        result.error = badReason.empty() ? "QNN_BATCH_NONFINITE" : badReason;
        return result;
      }
      auto hvx = phonelm::nicopedia_hvx_muon::update(s.parameters, g, s.momentum, s.adamM, s.adamV, c);
      hs.rpcStatus = hvx.rpcStatus;
      hs.fallback = hvx.fallback;
      hs.outputFinite = hvx.outputFinite;
      hs.kernelStatus = hvx.kernelStatus;
      hs.workerCount = hvx.workerCount;
      hs.workerCountDim = hvx.workerCountDim;
      hs.nsSteps = hvx.nsSteps;
      hs.workerIdentityOk = hvx.workerCount == 8 && hvx.workerCountDim == 8 && hvx.kernelStatus == 0;
      hs.ok = hs.rpcStatus == 0 && !hs.fallback && hs.outputFinite && hs.workerIdentityOk &&
              hs.nsSteps == 5;
      if (!hs.ok) {
        // HVX identity / NS5 / RPC / fallback / output finiteness must be
        // validated BEFORE publication: never let runStep publish a candidate
        // from an invalid HVX call.
        result.earlyFailure = true;
        result.rpcStatus = hvx.rpcStatus;
        result.fallback = hvx.fallback;
        result.outputFinite = hvx.outputFinite;
        result.error = !hvx.update.error.empty() ? hvx.update.error : "HVX_IDENTITY_OR_STATUS_INVALID";
        return result;
      }
      result.update = std::move(hvx.update);
      result.rpcStatus = 0;
      result.fallback = false;
      result.outputFinite = true;
      if (!result.update.error.empty()) result.error = result.update.error;
      return result;
    };
    const StepOutcome outcome = boundary::runStep(
        state, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", batchIds, dispatch, &capture);
    // Truthful all-four updated-state finite check (parameters, momentum,
    // Adam M, Adam V), and capture status attached to the matching step.
    const bool fourStatesFinite = allFiniteParams(state.parameters) &&
                                  allFiniteParams(state.momentum) &&
                                  allFiniteParams(state.adamM) && allFiniteParams(state.adamV);
    qs.updatedStateFinite = qs.updatedStateFinite && fourStatesFinite;
    if (capture.steps().empty() || capture.steps().size() > std::size_t(step) ||
        capture.steps().back().step != int(step))
      return failReport("CAPTURE_STEP", "LOSS1C_STEP_RECORD_MISSING");
    capture.setStepStatus(capture.steps().size() - 1, qs, hs);
    if (!outcome.ok || !outcome.published || !hs.ok || !allExamplesOk || !fourStatesFinite ||
        !qs.updatedStateFinite) {
      // No continuation after a bad step and no finalize/publication on ANY
      // failure.
      return failReport("STEP_" + std::to_string(step),
                        badReason.empty() ? "STEP_NOT_PUBLISHED_OR_INVALID" : badReason);
    }
  }
  if (!capture.finalize("loss1c-headless", Loss1cCapture::EvidenceMode::kDeviceQnn))
    return failReport("CAPTURE_FINALIZE", "LOSS1C_FINALIZE_FAILED");

  std::ostringstream out;
  out << "LOSS1C_HEADLESS_CAPTURE\nstatus=SUCCESS\nsteps=" << capture.steps().size()
      << "\nhost_only=false\nqnn_evidence=true\nsynthetic_only=true\n";
  for (std::size_t i = 0; i < capture.steps().size(); ++i) {
    const auto& s = capture.steps()[i];
    out << "step=" << s.step << " ok=" << (s.ok ? "true" : "false")
        << " published=" << (s.published ? "true" : "false")
        << " capture_failed=" << (s.captureFailed ? "true" : "false")
        << " qnn_executed=" << (s.qnn.executed ? "true" : "false")
        << " qnn_app_read_validated=" << (s.qnn.appReadValidated ? "true" : "false")
        << " hvx_worker_count=" << s.hvx.workerCount
        << " hvx_rpc_status=" << s.hvx.rpcStatus
        << " hvx_fallback=" << (s.hvx.fallback ? "true" : "false") << "\n";
  }
  out << runtime.apiTraceSummary() << runtime.diagnostics();
  return out.str();
#endif
}

}  // namespace phonelm::loss1c