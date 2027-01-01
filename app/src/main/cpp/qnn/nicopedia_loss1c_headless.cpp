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
  const Config config = productionConfig();
  std::string error;
  if (!tiny_lm::validateConfig(config, &error))
    return failReport("CONFIG", error);

  Loss1cCapture capture;
  if (!capture.initialize(outputRoot, outputName, kMarker, /*allowAbsoluteSandboxRoot=*/true))
    return failReport("OUTPUT_PATH", "LOSS1C_OUTPUT_PATH_REJECTED");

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

  Stream stream;
  bool allStepsOk = true;
  std::vector<QnnStatus> qnnStatus;
  std::vector<HvxStatus> hvxStatus;
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    const auto batch = makeBatch(stream, kBatchSize);
    QnnStatus qs;
    qs.prepared = true;
    qs.backend = "QNN_HTP+HVX_W8";
    qs.exampleCount = int(batch.size());
    TinyTransformerParameters gradient = zerosLike(state.parameters);
    double lossSum = 0.0;
    bool executeOk = true;
    for (const auto& example : batch) {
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
      qs.executed = qs.executed || executed;
      qs.appReadValidated = qs.appReadValidated || (executed && outputs.appReadValidated);
      if (!executed) {
        executeOk = false;
        qs.exampleLossFinite.push_back(false);
        qs.exampleGradientFinite.push_back(false);
        qs.exampleOutputFinite.push_back(false);
        continue;
      }
      const bool lossFinite = std::isfinite(outputs.loss);
      const bool gradientFinite = allFiniteParams(outputs.gradients);
      const bool outputFinite = allFinite(outputs.output);
      qs.exampleLossFinite.push_back(lossFinite);
      qs.exampleGradientFinite.push_back(gradientFinite);
      qs.exampleOutputFinite.push_back(outputFinite);
      if (!lossFinite || !gradientFinite) executeOk = false;
      if (lossFinite) lossSum += outputs.loss;
      if (gradientFinite) addScaled(gradient, outputs.gradients, 1.0f / float(kBatchSize));
    }
    const float loss = float(lossSum / double(kBatchSize));
    qs.batchLossFinite = std::isfinite(loss);
    qs.batchGradientFinite = allFiniteParams(gradient);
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
      if (!executeOk || !qs.batchLossFinite || !qs.batchGradientFinite) {
        result.earlyFailure = true;
        result.error = !executeOk ? "QNN_EXECUTE_FAILED" : "QNN_BATCH_NONFINITE";
        return result;
      }
      auto hvx = phonelm::nicopedia_hvx_muon::update(s.parameters, g, s.momentum, s.adamM, s.adamV, c);
      result.update = std::move(hvx.update);
      result.rpcStatus = hvx.rpcStatus;
      result.fallback = hvx.fallback;
      result.outputFinite = hvx.outputFinite;
      result.earlyFailure = false;
      hs.rpcStatus = hvx.rpcStatus;
      hs.fallback = hvx.fallback;
      hs.outputFinite = hvx.outputFinite;
      hs.kernelStatus = hvx.kernelStatus;
      hs.workerCount = hvx.workerCount;
      hs.workerCountDim = hvx.workerCountDim;
      hs.nsSteps = hvx.nsSteps;
      hs.workerIdentityOk = hvx.workerCount == 8 && hvx.workerCountDim == 8 && hvx.kernelStatus == 0;
      hs.ok = hs.rpcStatus == 0 && !hs.fallback && hs.outputFinite && hs.workerIdentityOk;
      if (!result.update.error.empty()) result.error = result.update.error;
      return result;
    };
    const StepOutcome outcome = boundary::runStep(
        state, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", batchIds, dispatch, &capture);
    qs.updatedStateFinite = qs.updatedStateFinite && allFiniteParams(state.parameters);
    const std::size_t index = capture.steps().size() - 1;
    capture.setStepStatus(index, qs, hs);
    if (!outcome.ok || !outcome.published || !hs.ok) allStepsOk = false;
    qnnStatus.push_back(qs);
    hvxStatus.push_back(hs);
  }
  if (!capture.finalize("loss1c-headless"))
    return failReport("CAPTURE_FINALIZE", "LOSS1C_FINALIZE_FAILED");

  std::ostringstream out;
  out << "LOSS1C_HEADLESS_CAPTURE\nstatus=" << (allStepsOk ? "SUCCESS" : "FAILED")
      << "\nsteps=" << capture.steps().size()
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
}

}  // namespace phonelm::loss1c
