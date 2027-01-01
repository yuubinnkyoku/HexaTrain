// SPDX-License-Identifier: Apache-2.0
// loss-1b offline host test for the opt-in debug-only capture adapter.
//
// Defines NICOPEDIA_MUON_CAPTURE_HOOK=1 for this translation unit only (the
// production build leaves it at 0, so the hooks are compiled out there).
// Exercises the adapter around the same deterministic synthetic batch and the
// production mixed Original Muon + Aux Adam update used by loss-1a, checks the
// 60 captured tensors equal the loss-1a direct capture bitwise, and injects
// failed RPC / nonfinite / fallback / error statuses to verify that no
// post-state is published on failure.
#define NICOPEDIA_MUON_CAPTURE_HOOK 1
#include "nicopedia_muon_capture_adapter.h"
#include "nicopedia_muon_optimizer.h"
#include "tiny_language_model_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using phonelm::tiny_lm::AttentionGate;
using phonelm::tiny_lm::Config;
using phonelm::qnn::TinyTransformerParameters;
namespace capture = phonelm::nicopedia_muon_capture;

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

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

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
  for (const auto& info : phonelm::tiny_lm::parameterRegistry(out))
    std::fill(const_cast<std::vector<float>*>(info.values)->begin(),
              const_cast<std::vector<float>*>(info.values)->end(), 0.0f);
  return out;
}

void addScaled(TinyTransformerParameters& destination,
               const TinyTransformerParameters& source, float scale) {
  const auto d = phonelm::tiny_lm::parameterRegistry(destination);
  const auto s = phonelm::tiny_lm::parameterRegistry(source);
  require(d.size() == s.size(), "LOSS1B_GRADIENT_REGISTRY_SIZE");
  for (std::size_t i = 0; i < d.size(); ++i) {
    require(d[i].name == s[i].name && d[i].shape == s[i].shape,
            "LOSS1B_GRADIENT_REGISTRY_IDENTITY");
    auto& dest = *const_cast<std::vector<float>*>(d[i].values);
    const auto& src = *s[i].values;
    for (std::size_t j = 0; j < dest.size(); ++j) dest[j] += src[j] * scale;
  }
}

struct Captured {
  std::vector<std::string> suffixes;
  std::vector<std::vector<float>> preW, preMomentum, gradient, postW, postMomentum;
};

std::vector<capture::LayerMatrix> layerNine(const TinyTransformerParameters& p) {
  return capture::layerNineMuon(p);
}

std::string hashFloat(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return capture::sha256Hex(bytes);
}

// Direct (loss-1a style) capture for the equivalence check.
std::vector<Captured> directCapture(const Config& config,
                                    const std::vector<Example>& examples) {
  TinyTransformerParameters parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
  TinyTransformerParameters momentum = zerosLike(parameters);
  TinyTransformerParameters adamM = zerosLike(parameters);
  TinyTransformerParameters adamV = zerosLike(parameters);
  std::vector<Captured> out;
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    TinyTransformerParameters gradient = zerosLike(parameters);
    for (std::uint32_t b = 0; b < kBatchSize; ++b) {
      const Example& example = examples[std::size_t(step - 1) * kBatchSize + b];
      const auto result = phonelm::tiny_lm::forwardBackwardGeneralized(
          config, phonelm::tiny_lm::oneHot(example.input, config.vocabularySize),
          phonelm::tiny_lm::oneHot(example.target, config.vocabularySize), parameters, 0.0f);
      addScaled(gradient, result.gradients, 1.0f / float(kBatchSize));
    }
    Captured c;
    const auto pre = layerNine(parameters);
    const auto pm = layerNine(momentum);
    const auto g = layerNine(gradient);
    for (std::size_t i = 0; i < pre.size(); ++i) {
      c.suffixes.push_back(pre[i].suffix);
      c.preW.push_back(*pre[i].values);
      c.preMomentum.push_back(*pm[i].values);
      c.gradient.push_back(*g[i].values);
    }
    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = kMuonLr;
    updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
    updateConfig.momentum = kMomentum;
    updateConfig.nesterov = kNesterov;
    updateConfig.nsSteps = kNsSteps;
    updateConfig.optimizerStep = step;
    auto update = phonelm::nicopedia_muon::update(parameters, gradient, momentum, adamM, adamV, updateConfig);
    require(update.error.empty(), "LOSS1B_DIRECT_UPDATE:" + update.error);
    const auto post = layerNine(update.parameters);
    const auto postM = layerNine(update.muonMomentum);
    for (std::size_t i = 0; i < post.size(); ++i) {
      c.postW.push_back(*post[i].values);
      c.postMomentum.push_back(*postM[i].values);
    }
    parameters = std::move(update.parameters);
    momentum = std::move(update.muonMomentum);
    adamM = std::move(update.auxiliaryAdamM);
    adamV = std::move(update.auxiliaryAdamV);
    out.push_back(std::move(c));
  }
  return out;
}

// Run the adapter-driven path (same as the production boundary order).
void runAdapter(const Config& config, const std::vector<Example>& examples,
                const std::string& dir) {
  auto& adapter = capture::Adapter::instance();
  adapter.disarm();
  require(adapter.armForSyntheticTest(dir, capture::kSyntheticMarker),
          "LOSS1B_ARM_FAILED");
  TinyTransformerParameters parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
  TinyTransformerParameters momentum = zerosLike(parameters);
  TinyTransformerParameters adamM = zerosLike(parameters);
  TinyTransformerParameters adamV = zerosLike(parameters);
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    TinyTransformerParameters gradient = zerosLike(parameters);
    double lossSum = 0.0;
    for (std::uint32_t b = 0; b < kBatchSize; ++b) {
      const Example& example = examples[std::size_t(step - 1) * kBatchSize + b];
      const auto result = phonelm::tiny_lm::forwardBackwardGeneralized(
          config, phonelm::tiny_lm::oneHot(example.input, config.vocabularySize),
          phonelm::tiny_lm::oneHot(example.target, config.vocabularySize), parameters, 0.0f);
      lossSum += result.loss;
      addScaled(gradient, result.gradients, 1.0f / float(kBatchSize));
    }
    const float loss = float(lossSum / double(kBatchSize));
    capture::StepInfo info;
    info.step = int(step);
    for (std::uint32_t b = 0; b < kBatchSize; ++b) info.batchIds.push_back((step - 1) * kBatchSize + b);
    info.loss = loss;
    info.muonLearningRate = kMuonLr;
    info.auxiliaryAdamLearningRate = kAuxAdamLr;
    info.momentum = kMomentum;
    info.nesterov = kNesterov;
    info.nsSteps = kNsSteps;
    info.optimizerStep = step;
    info.backend = "CPU";
    adapter.beforeUpdate(parameters, momentum, gradient, info);
    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = kMuonLr;
    updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
    updateConfig.momentum = kMomentum;
    updateConfig.nesterov = kNesterov;
    updateConfig.nsSteps = kNsSteps;
    updateConfig.optimizerStep = step;
    auto update = phonelm::nicopedia_muon::update(parameters, gradient, momentum, adamM, adamV, updateConfig);
    require(update.error.empty(), "LOSS1B_UPDATE:" + update.error);
    capture::UpdateStatus status;
    status.rpcStatus = 0;
    status.fallback = false;
    status.outputFinite = true;
    status.updateError = false;
    status.healthOk = update.health.gradientFinite && update.health.momentumFinite &&
        update.health.normalizedFinite && update.health.nsOutputFinite &&
        update.health.updateFinite && update.health.parametersFinite;
    status.published = true;
    adapter.afterUpdate(update.parameters, update.muonMomentum, status);
    parameters = std::move(update.parameters);
    momentum = std::move(update.muonMomentum);
    adamM = std::move(update.auxiliaryAdamM);
    adamV = std::move(update.auxiliaryAdamV);
  }
  adapter.finalize();
}

std::map<std::string, std::vector<float>> readAdapterTensors(const std::string& dir) {
  std::map<std::string, std::vector<float>> out;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    if (name == "manifest.json" || entry.path().extension() != ".f32") continue;
    std::ifstream in(entry.path(), std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    require(raw.size() % 4 == 0, "LOSS1B_TENSOR_SIZE");
    std::vector<float> values(raw.size() / 4);
    std::memcpy(values.data(), raw.data(), raw.size());
    out[name] = std::move(values);
  }
  return out;
}

std::vector<float> expectedTensor(const std::vector<Captured>& direct, std::size_t step,
                                  const std::string& role, std::size_t idx) {
  const auto& c = direct[step];
  if (role == "pre_w") return c.preW[idx];
  if (role == "pre_momentum") return c.preMomentum[idx];
  if (role == "gradient") return c.gradient[idx];
  if (role == "post_w") return c.postW[idx];
  if (role == "post_momentum") return c.postMomentum[idx];
  throw std::runtime_error("LOSS1B_ROLE");
}

int fails = 0;
void check(bool condition, const std::string& name) {
  std::cout << (condition ? "PASS " : "FAIL ") << name << "\n";
  if (!condition) ++fails;
}

// Failure injection: a step whose status indicates RPC failure / fallback /
// nonfinite / error must not record post-state.
void failureInjection(const Config& config, const std::vector<Example>& examples,
                      const std::string& dir) {
  auto& adapter = capture::Adapter::instance();
  for (const char* kind : {"rpc", "fallback", "nonfinite", "error"}) {
    adapter.disarm();
    require(adapter.armForSyntheticTest(dir, capture::kSyntheticMarker), "LOSS1B_ARM_FAILED");
    TinyTransformerParameters parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
    TinyTransformerParameters momentum = zerosLike(parameters);
    TinyTransformerParameters adamM = zerosLike(parameters);
    TinyTransformerParameters adamV = zerosLike(parameters);
    TinyTransformerParameters gradient = zerosLike(parameters);
    for (std::uint32_t b = 0; b < kBatchSize; ++b) {
      const Example& example = examples[b];
      const auto result = phonelm::tiny_lm::forwardBackwardGeneralized(
          config, phonelm::tiny_lm::oneHot(example.input, config.vocabularySize),
          phonelm::tiny_lm::oneHot(example.target, config.vocabularySize), parameters, 0.0f);
      addScaled(gradient, result.gradients, 1.0f / float(kBatchSize));
    }
    capture::StepInfo info;
    info.step = 1;
    info.loss = 0.0f;
    info.muonLearningRate = kMuonLr;
    info.auxiliaryAdamLearningRate = kAuxAdamLr;
    info.momentum = kMomentum;
    info.nesterov = kNesterov;
    info.nsSteps = kNsSteps;
    info.optimizerStep = 1;
    info.backend = "CPU";
    adapter.beforeUpdate(parameters, momentum, gradient, info);
    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = kMuonLr;
    updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
    updateConfig.momentum = kMomentum;
    updateConfig.nesterov = kNesterov;
    updateConfig.nsSteps = kNsSteps;
    updateConfig.optimizerStep = 1;
    auto update = phonelm::nicopedia_muon::update(parameters, gradient, momentum, adamM, adamV, updateConfig);
    capture::UpdateStatus status;
    status.published = true;
    if (std::string(kind) == "rpc") status.rpcStatus = 7;
    if (std::string(kind) == "fallback") status.fallback = true;
    if (std::string(kind) == "nonfinite") status.outputFinite = false;
    if (std::string(kind) == "error") status.updateError = true;
    adapter.afterUpdate(update.parameters, update.muonMomentum, status);
    adapter.finalize();
    const auto tensors = readAdapterTensors(dir);
    bool hasPost = false;
    bool hasPre = false;
    for (const auto& kv : tensors) {
      if (kv.first.find("post_w") != std::string::npos || kv.first.find("post_momentum") != std::string::npos) hasPost = true;
      if (kv.first.find("pre_w") != std::string::npos) hasPre = true;
    }
    check(!hasPost && hasPre, std::string("failure_injection_") + kind + "_no_post_state");
    // The manifest must record the failed step.
    {
      std::ifstream manifest(std::filesystem::path(dir) / "manifest.json");
      std::stringstream buffer;
      buffer << manifest.rdbuf();
      const std::string text = buffer.str();
      check(text.find("\"failed\": true") != std::string::npos, std::string("failure_injection_") + kind + "_manifest_failed");
    }
    adapter.disarm();
    std::filesystem::remove_all(dir);
  }
}

}  // namespace

int main() {
  try {
    const Config config = productionConfig();
    std::string error;
    require(phonelm::tiny_lm::validateConfig(config, &error), "LOSS1B_CONFIG:" + error);
    Stream stream;
    std::vector<Example> examples;
    examples.reserve(kBatchSize * kSteps);
    for (std::uint32_t s = 0; s < kSteps; ++s) {
      auto batch = makeBatch(stream, kBatchSize);
      examples.insert(examples.end(), batch.begin(), batch.end());
    }
    // Census check (gated headwise_g1_sigmoid: aux 138,368 = 135,936 + 19*64*2).
    {
      const auto parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      phonelm::tiny_lm::ParameterPartition split;
      require(phonelm::tiny_lm::splitParameterRegistry(parameters, &split, &error), "LOSS1B_SPLIT:" + error);
      require(split.muon.size() == 114, "LOSS1B_MUON_MATRIX_CENSUS");
      require(split.auxiliaryAdam.size() == 97, "LOSS1B_AUX_REGISTRY_CENSUS");
      std::uint64_t muonElements = 0, auxElements = 0;
      for (const auto& e : split.muon) muonElements += e.values->size();
      for (const auto& e : split.auxiliaryAdam) auxElements += e.values->size();
      require(muonElements == 622592, "LOSS1B_MUON_PARAMETER_CENSUS");
      require(auxElements == 138368, "LOSS1B_AUX_PARAMETER_CENSUS");
      require(phonelm::tiny_lm::parameterElementCount(parameters) == 760960, "LOSS1B_TOTAL_PARAMETER_CENSUS");
    }
    // 1. Unarmed adapter is a no-op (production default: macro 0 / not armed).
    {
      auto& adapter = capture::Adapter::instance();
      adapter.disarm();
      require(!adapter.armed(), "LOSS1B_UNARMED_DEFAULT");
      const std::string dir = "build/private-data/loss1b/adapter";
      std::filesystem::remove_all(dir);
      adapter.beforeUpdate(phonelm::tiny_lm::initialParameters(config, kSeed),
                           zerosLike(phonelm::tiny_lm::initialParameters(config, kSeed)),
                           zerosLike(phonelm::tiny_lm::initialParameters(config, kSeed)),
                           capture::StepInfo{});
      capture::UpdateStatus status;
      adapter.afterUpdate(phonelm::tiny_lm::initialParameters(config, kSeed),
                          zerosLike(phonelm::tiny_lm::initialParameters(config, kSeed)), status);
      adapter.finalize();
      check(!std::filesystem::exists(dir), "unarmed_no_output");
    }
    // 2. Arming refuses wrong marker and wrong directory.
    {
      auto& adapter = capture::Adapter::instance();
      adapter.disarm();
      check(!adapter.armForSyntheticTest("build/private-data/loss1b/adapter", "not-synthetic"),
            "arm_rejects_wrong_marker");
      check(!adapter.armForSyntheticTest("build/private-data/other", capture::kSyntheticMarker),
            "arm_rejects_wrong_dir");
      check(adapter.armForSyntheticTest("build/private-data/loss1b/adapter", capture::kSyntheticMarker),
            "arm_accepts_synthetic_fixture");
      adapter.disarm();
    }
    // 3. Adapter path vs direct (loss-1a style) capture: same 60 tensors.
    const std::string dir = "build/private-data/loss1b/adapter";
    std::filesystem::remove_all(dir);
    runAdapter(config, examples, dir);
    const auto adapterTensors = readAdapterTensors(dir);
    const auto direct = directCapture(config, examples);
    check(adapterTensors.size() == 60, "adapter_tensor_count_60");
    int matched = 0;
    for (std::size_t s = 0; s < direct.size(); ++s) {
      for (std::size_t i = 0; i < direct[s].suffixes.size(); ++i) {
        for (const char* role : {"pre_w", "pre_momentum", "gradient", "post_w", "post_momentum"}) {
          const std::string name = "step" + std::to_string(s + 1) + "." + role + "." + direct[s].suffixes[i] + ".f32";
          auto it = adapterTensors.find(name);
          if (it != adapterTensors.end() && it->second == expectedTensor(direct, s, role, i)) ++matched;
        }
      }
    }
    check(matched == 60, "adapter_equals_direct_60_tensors");
    check(hashFloat(adapterTensors.at("step1.pre_w.wq.f32")) == hashFloat(direct[0].preW[0]), "sha_equivalence_pre_w");
    // Manifest carries effective LR / backend / status metadata.
    {
      std::ifstream manifest(std::filesystem::path(dir) / "manifest.json");
      std::stringstream buffer;
      buffer << manifest.rdbuf();
      const std::string text = buffer.str();
      check(text.find("\"schema\": \"loss1a.host_capture.v1\"") != std::string::npos, "manifest_schema_reused");
      check(text.find("\"backend\": \"CPU\"") != std::string::npos, "manifest_backend");
      check(text.find("\"muon\": 0.004999999888") != std::string::npos, "manifest_effective_lr_muon");
      check(text.find("\"aux_adam\": 0.002199999988") != std::string::npos, "manifest_effective_lr_aux");
      check(text.find("\"failed\": false") != std::string::npos, "manifest_step_ok");
      check(text.find("\"capture_adapter\": true") != std::string::npos, "manifest_adapter_flag");
    }
    // 4. Failure injection: no post-state on failed RPC / fallback / nonfinite / error.
    failureInjection(config, examples, "build/private-data/loss1b/inject");
    // 5. Determinism of the adapter path: re-run gives identical tensors.
    std::filesystem::remove_all(dir);
    runAdapter(config, examples, dir);
    const auto again = readAdapterTensors(dir);
    check(again.size() == adapterTensors.size() && again == adapterTensors, "adapter_determinism");
    std::cout << "loss1b_capture_adapter_test=" << (fails == 0 ? "PASS" : "FAIL") << " fails=" << fails << "\n";
    return fails == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "loss1b_capture_adapter_test=FAIL error=" << e.what() << "\n";
    return 1;
  }
}
