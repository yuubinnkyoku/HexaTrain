// SPDX-License-Identifier: Apache-2.0
// loss-1b offline host test for the per-run synthetic capture adapter and the
// reusable shared optimizer boundary helper.
//
// There is no global singleton and no production hook: the test constructs an
// explicit SyntheticCaptureAdapter per run and passes it to
// nicopedia_muon_boundary::runStep together with a CPU dispatch (or an
// HVX-like injected result for failure injection).  It reproduces the same 60
// tensors as loss-1a, and checks unarmed normal execution, failure injection
// (RPC / fallback / nonfinite / health / update error), all-or-nothing post
// validation, destination reuse / traversal / symlink rejection, output
// errors, and "no pending after a failed step".
#include "nicopedia_muon_boundary.h"
#include "nicopedia_muon_capture_adapter.h"
#include "nicopedia_muon_optimizer.h"
#include "tiny_language_model_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
#include <limits>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using phonelm::tiny_lm::AttentionGate;
using phonelm::tiny_lm::Config;
using phonelm::qnn::TinyTransformerParameters;
namespace boundary = phonelm::nicopedia_muon_boundary;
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
const std::string kRoot = "build/private-data/loss1b";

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

TinyTransformerParameters batchGradient(const Config& config,
                                        const std::vector<Example>& examples,
                                        std::uint32_t step,
                                        const TinyTransformerParameters& parameters,
                                        float* lossOut) {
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
  if (lossOut) *lossOut = float(lossSum / double(kBatchSize));
  return gradient;
}

std::vector<capture::LayerMatrix> layerNine(const TinyTransformerParameters& p) {
  return capture::layerNineMuon(p);
}

// Direct (loss-1a style) capture for the 60-tensor equivalence check.
struct DirectStep {
  std::vector<std::string> suffixes;
  std::vector<std::vector<float>> preW, preMomentum, gradient, postW, postMomentum;
};

std::vector<DirectStep> directCapture(const Config& config,
                                      const std::vector<Example>& examples) {
  TinyTransformerParameters parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
  TinyTransformerParameters momentum = zerosLike(parameters);
  TinyTransformerParameters adamM = zerosLike(parameters);
  TinyTransformerParameters adamV = zerosLike(parameters);
  std::vector<DirectStep> out;
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    float loss = 0.0f;
    TinyTransformerParameters gradient = batchGradient(config, examples, step, parameters, &loss);
    DirectStep c;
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

std::vector<float> expectedTensor(const std::vector<DirectStep>& direct, std::size_t step,
                                  const std::string& role, std::size_t idx) {
  const auto& c = direct[step];
  if (role == "pre_w") return c.preW[idx];
  if (role == "pre_momentum") return c.preMomentum[idx];
  if (role == "gradient") return c.gradient[idx];
  if (role == "post_w") return c.postW[idx];
  if (role == "post_momentum") return c.postMomentum[idx];
  throw std::runtime_error("LOSS1B_ROLE");
}

std::map<std::string, std::vector<float>> readTensors(const std::filesystem::path& dir) {
  std::map<std::string, std::vector<float>> out;
  if (!std::filesystem::exists(dir)) return out;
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

std::string readText(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

// Run the two production mixed updates through the boundary helper with an
// explicit per-run adapter instance.
void runAdapter(const Config& config, const std::vector<Example>& examples,
                const std::string& outputName, capture::SyntheticCaptureAdapter& adapter) {
  require(adapter.initialize(kRoot, outputName, capture::kSyntheticMarker),
          "LOSS1B_INIT_FAILED");
  boundary::State state;
  state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
  state.momentum = zerosLike(state.parameters);
  state.adamM = zerosLike(state.parameters);
  state.adamV = zerosLike(state.parameters);
  for (std::uint32_t step = 1; step <= kSteps; ++step) {
    float loss = 0.0f;
    TinyTransformerParameters gradient =
        batchGradient(config, examples, step, state.parameters, &loss);
    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = kMuonLr;
    updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
    updateConfig.momentum = kMomentum;
    updateConfig.nesterov = kNesterov;
    updateConfig.nsSteps = kNsSteps;
    updateConfig.optimizerStep = step;
    std::vector<std::uint32_t> batchIds;
    for (std::uint32_t b = 0; b < kBatchSize; ++b) batchIds.push_back((step - 1) * kBatchSize + b);
    auto dispatch = [&](const boundary::State& s, const TinyTransformerParameters& g,
                        const phonelm::nicopedia_muon::Config& c) {
      return boundary::dispatchCpu(s, g, c);
    };
    auto outcome = boundary::runStep(state, gradient, updateConfig, int(step), loss, "CPU",
                                     batchIds, dispatch, &adapter);
    require(outcome.ok && outcome.published, "LOSS1B_RUNSTEP_FAILED");
  }
  require(adapter.finalize(), "LOSS1B_FINALIZE_FAILED");
}

// Digest of the four caller states (parameters, momentum, Adam M, Adam V).
std::string stateDigest(const boundary::State& state) {
  std::vector<std::uint8_t> bytes;
  for (const TinyTransformerParameters* p : {&state.parameters, &state.momentum,
                                              &state.adamM, &state.adamV}) {
    for (const auto& info : phonelm::tiny_lm::parameterRegistry(*p)) {
      bytes.insert(bytes.end(), info.name.begin(), info.name.end());
      bytes.push_back(0);
      const auto count = std::uint32_t(info.values->size());
      for (int shift = 0; shift < 32; shift += 8) bytes.push_back(std::uint8_t((count >> shift) & 0xffu));
      const auto* raw = reinterpret_cast<const std::uint8_t*>(info.values->data());
      bytes.insert(bytes.end(), raw, raw + info.values->size() * sizeof(float));
    }
  }
  return capture::sha256Hex(bytes);
}

// Records what the observer sees; it cannot alter the returned outcome.
struct RecordingObserver final : public boundary::Observer {
  int beforeCount = 0;
  int afterCount = 0;
  bool lastPublished = false;
  bool lastOk = false;
  const TinyTransformerParameters* lastPostW = nullptr;
  void beforeUpdate(const boundary::StepInput&) override { ++beforeCount; }
  void afterUpdate(const boundary::StepOutcome& outcome, const TinyTransformerParameters* postW,
                   const TinyTransformerParameters* postMomentum) override {
    ++afterCount;
    lastPublished = outcome.published;
    lastOk = outcome.ok;
    lastPostW = postW;
    (void)postMomentum;
  }
};

int fails = 0;
void check(bool condition, const std::string& name) {
  std::cout << (condition ? "PASS " : "FAIL ") << name << "\n";
  if (!condition) ++fails;
}

// Fresh destination name per run (reused destinations are rejected).
std::string freshName(const std::string& tag, int counter) {
  return "adapter-" + tag + "-" + std::to_string(counter);
}

int counter = 0;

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
    // Census (gated headwise_g1_sigmoid: aux 138,368 = 135,936 + 19*64*2).
    {
      const auto parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      phonelm::tiny_lm::ParameterPartition split;
      require(phonelm::tiny_lm::splitParameterRegistry(parameters, &split, &error), "LOSS1B_SPLIT:" + error);
      require(split.muon.size() == 114 && split.auxiliaryAdam.size() == 97, "LOSS1B_REGISTRY_CENSUS");
      std::uint64_t muonElements = 0, auxElements = 0;
      for (const auto& e : split.muon) muonElements += e.values->size();
      for (const auto& e : split.auxiliaryAdam) auxElements += e.values->size();
      require(muonElements == 622592 && auxElements == 138368, "LOSS1B_PARAMETER_CENSUS");
      require(phonelm::tiny_lm::parameterElementCount(parameters) == 760960, "LOSS1B_TOTAL_CENSUS");
    }
    // Prepare a clean root for this test without removing a pre-created
    // symlink entry (the symlink rejection case uses it).
    std::filesystem::create_directories(kRoot);
    {
      std::error_code ec;
      for (const auto& entry : std::filesystem::directory_iterator(kRoot, ec)) {
        const std::string n = entry.path().filename().string();
        if (n.rfind("adapter-", 0) == 0 || n == "_target" || n == "x" ||
            (entry.path().extension() == ".tmp"))
          std::filesystem::remove_all(entry.path(), ec);
      }
    }

    // 1. Unarmed normal path: boundary helper with no observer (production
    //    default) runs the CPU update and writes nothing.
    {
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      auto outcome = boundary::runStep(
          state, gradient, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          nullptr);
      check(outcome.ok && outcome.published, "unarmed_normal_path_ok_published");
      { bool anyOutput = false; std::error_code ec; for (const auto& e : std::filesystem::directory_iterator(kRoot, ec)) if (e.path().filename().string().rfind("adapter-", 0) == 0) anyOutput = true; check(!anyOutput, "unarmed_no_output"); }
    }

    // 2. Adapter instance: 60 tensors equal to the direct (loss-1a style) capture.
    const std::string nameOk = freshName("ok", ++counter);
    capture::SyntheticCaptureAdapter adapter;
    runAdapter(config, examples, nameOk, adapter);
    const auto adapterTensors = readTensors(std::filesystem::path(kRoot) / nameOk);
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
    {
      const std::string manifest = readText(std::filesystem::path(kRoot) / nameOk / "manifest.json");
      check(manifest.find("\"schema\": \"loss1a.host_capture.v1\"") != std::string::npos, "manifest_schema_reused");
      check(manifest.find("\"backend\": \"CPU\"") != std::string::npos, "manifest_backend");
      check(manifest.find("\"muon\": 0.004999999888") != std::string::npos, "manifest_effective_lr_muon");
      check(manifest.find("\"aux_adam\": 0.002199999988") != std::string::npos, "manifest_effective_lr_aux");
      check(manifest.find("\"failed\": false") != std::string::npos, "manifest_step_ok");
      check(manifest.find("\"published\": true") != std::string::npos, "manifest_published_true");
      check(manifest.find("\"instance_only\": true") != std::string::npos, "manifest_instance_only");
      check(manifest.find("\"production_hook\": false") != std::string::npos, "manifest_no_production_hook");
    }

    // 3. Reused destination rejected; no stale output.
    {
      capture::SyntheticCaptureAdapter reuse;
      check(!reuse.initialize(kRoot, nameOk, capture::kSyntheticMarker), "reuse_destination_rejected");
      check(!reuse.initialize(kRoot, nameOk, "wrong-marker"), "wrong_marker_rejected");
      check(!reuse.initialize("build/private-data/other", "x", capture::kSyntheticMarker),
            "wrong_root_rejected");
      check(!reuse.initialize(kRoot, "../escape", capture::kSyntheticMarker), "traversal_rejected");
      check(!reuse.initialize(kRoot, "a/b", capture::kSyntheticMarker), "slash_rejected");
    }

    // 4. Success followed by failure: step 1 ok, step 2 injected RPC failure ->
    //    step 2 has no post data, no pending left, manifest records failed.
    {
      const std::string name = freshName("success-then-fail", ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      float loss = 0.0f;
      TinyTransformerParameters g1 = batchGradient(config, examples, 1, state.parameters, &loss);
      auto ok1 = boundary::runStep(
          state, g1, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          &a);
      check(ok1.ok && ok1.published, "success_then_fail_step1_ok");
      TinyTransformerParameters g2 = batchGradient(config, examples, 2, state.parameters, &loss);
      updateConfig.optimizerStep = 2;
      auto fail2 = boundary::runStep(
          state, g2, updateConfig, 2, loss, "HVX_W8", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) {
            (void)s; (void)g; (void)c;
            boundary::BackendResult r;
            r.rpcStatus = 7;
            r.earlyFailure = true;
            r.error = "HVX_RPC_STATUS_7";
            return r;
          },
          &a);
      check(!fail2.ok && !fail2.published && fail2.rpcStatus == 7, "success_then_fail_step2_failed");
      check(a.finalize(), "success_then_fail_finalize");
      const auto tensors = readTensors(std::filesystem::path(kRoot) / name);
      int step2Post = 0;
      for (const auto& kv : tensors) {
        if (kv.first.find("step2.post_w") != std::string::npos ||
            kv.first.find("step2.post_momentum") != std::string::npos) ++step2Post;
      }
      check(step2Post == 0, "success_then_fail_no_step2_post");
      check(tensors.size() == 48, "success_then_fail_tensor_count_48");  // step1 30 + step2 pre/gradient 18
      const std::string manifest = readText(std::filesystem::path(kRoot) / name / "manifest.json");
      check(manifest.find("\"failed\": true") != std::string::npos, "success_then_fail_manifest_failed");
    }

    // 5. HVX-like early failure injections: rpc, fallback, nonfinite, health,
    //    update error.  Each records failed with published=false, no post data.
    for (const char* kind : {"rpc", "fallback", "nonfinite", "health", "update_error", "early"}) {
      const std::string name = freshName(std::string("inject-") + kind, ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      const std::string k = kind;
      auto dispatch = [&](const boundary::State& s, const TinyTransformerParameters& g,
                          const phonelm::nicopedia_muon::Config& c) {
        auto r = boundary::dispatchCpu(s, g, c);
        if (k == "rpc") r.rpcStatus = 7;
        if (k == "fallback") r.fallback = true;
        if (k == "nonfinite") r.outputFinite = false;
        if (k == "health") r.update.health.momentumFinite = false;
        if (k == "update_error") r.update.error = "MUON_MOMENTUM_NONFINITE";
        if (k == "early") { r.earlyFailure = true; r.error = "HVX_NOT_BUILT"; r.update = phonelm::nicopedia_muon::Result{}; }
        return r;
      };
      const std::string before = stateDigest(state);
      auto outcome = boundary::runStep(state, gradient, updateConfig, 1, loss, "HVX_W8", {},
                                       dispatch, &a);
      check(!outcome.ok && !outcome.published, std::string("inject_") + kind + "_failed_unpublished");
      check(stateDigest(state) == before, std::string("inject_") + kind + "_state_unchanged");
      require(a.finalize(), "INJECT_FINALIZE");
      const auto tensors = readTensors(std::filesystem::path(kRoot) / name);
      bool hasPost = false;
      for (const auto& kv : tensors)
        if (kv.first.find("post_w") != std::string::npos || kv.first.find("post_momentum") != std::string::npos)
          hasPost = true;
      check(!hasPost, std::string("inject_") + kind + "_no_post");
      check(tensors.size() == 18, std::string("inject_") + kind + "_pre_gradient_18");
      const std::string manifest = readText(std::filesystem::path(kRoot) / name / "manifest.json");
      check(manifest.find("\"failed\": true") != std::string::npos &&
            manifest.find("\"published\": false") != std::string::npos,
            std::string("inject_") + kind + "_manifest");
    }

    // 6. Invalid final matrix (NaN in one of six post matrices): all-or-nothing,
    //    no post data for any matrix.
    {
      const std::string name = freshName("invalid-post", ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      boundary::runStep(
          state, gradient, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) {
            auto r = boundary::dispatchCpu(s, g, c);
            r.update.parameters.layers[8].wq[0] = std::numeric_limits<float>::quiet_NaN();
            return r;
          },
          &a);
      require(a.finalize(), "INVALID_POST_FINALIZE");
      const auto tensors = readTensors(std::filesystem::path(kRoot) / name);
      bool hasPost = false;
      for (const auto& kv : tensors)
        if (kv.first.find("post_w") != std::string::npos || kv.first.find("post_momentum") != std::string::npos)
          hasPost = true;
      check(!hasPost, "invalid_post_no_post_any_matrix");
      const std::string manifest = readText(std::filesystem::path(kRoot) / name / "manifest.json");
      // Candidate validation rejects before publication: the step is failed
      // (not published), never a capture-only failure.
      check(manifest.find("\"failed\": true") != std::string::npos &&
            manifest.find("\"published\": false") != std::string::npos,
            "invalid_post_manifest_failed");
    }

    // 6b. Capture-side validation failure (observer-only) must not overwrite
    //     the true publication status: the step was published (ok=true,
    //     published=true) but the post state seen by the adapter is invalid,
    //     so capture_failed=true, published stays true and no post data is
    //     recorded.
    {
      const std::string name = freshName("capture-failed", ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      boundary::StepInput input;
      input.preW = &state.parameters;
      input.preMomentum = &state.momentum;
      input.gradient = &gradient;
      input.config = updateConfig;
      input.step = 1;
      input.loss = loss;
      input.backend = "CPU";
      a.beforeUpdate(input);
      // Published outcome, but the post state handed to the observer has a NaN
      // in one of the six layer-9 matrices.
      boundary::StepOutcome outcome;
      outcome.ok = true;
      outcome.published = true;
      TinyTransformerParameters badPost = state.parameters;
      badPost.layers[8].w2[badPost.layers[8].w2.size() - 1] = std::numeric_limits<float>::quiet_NaN();
      a.afterUpdate(outcome, &badPost, &state.momentum);
      require(a.finalize(), "CAPTURE_FAILED_FINALIZE");
      const std::string manifest = readText(std::filesystem::path(kRoot) / name / "manifest.json");
      check(manifest.find("\"capture_failed\": true") != std::string::npos, "capture_failed_recorded");
      check(manifest.find("\"published\": true") != std::string::npos, "capture_failed_keeps_published_true");
      check(manifest.find("\"failed\": false") != std::string::npos, "capture_failed_not_step_failed");
      check(manifest.find("\"post_state_recorded\": false") != std::string::npos, "capture_failed_no_post_state");
      const auto tensors = readTensors(std::filesystem::path(kRoot) / name);
      bool hasPost = false;
      for (const auto& kv : tensors)
        if (kv.first.find("post_w") != std::string::npos || kv.first.find("post_momentum") != std::string::npos)
          hasPost = true;
      check(!hasPost, "capture_failed_no_post_tensors");
    }

    // 7. Output errors: destination file created after initialize -> finalize
    //    fails and leaves no output/staging.
    {
      const std::string name = freshName("output-error", ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      boundary::runStep(
          state, gradient, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          &a);
      { std::ofstream blocker(std::filesystem::path(kRoot) / name); blocker << "x"; }
      check(!a.finalize(), "output_error_finalize_fails");
      check(!std::filesystem::exists(std::filesystem::path(kRoot) / (name + ".tmp")), "output_error_no_staging");
    }

    // 8. Symlink rejection: if a symlink exists at the destination root, init
    //    must refuse (only when the platform allows symlink creation).
    {
      std::error_code ec;
      std::filesystem::create_directories(kRoot);
      // A pre-existing symlink (created by the test harness) must be rejected.
      const std::filesystem::path link = std::filesystem::path(kRoot) / "symlink-test";
      std::error_code lex;
      bool preexisting = std::filesystem::is_symlink(std::filesystem::symlink_status(link, lex));
#if defined(_WIN32)
      {
        const DWORD attrs = ::GetFileAttributesW(link.c_str());
        if (attrs != INVALID_FILE_ATTRIBUTES &&
            (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) preexisting = true;
      }
#endif
      if (!preexisting) std::filesystem::create_directory_symlink("target", link, ec);
      if (preexisting || !ec) {
        capture::SyntheticCaptureAdapter a;
        check(!a.initialize(kRoot, "symlink-test", capture::kSyntheticMarker), "symlink_dest_rejected");
        if (!preexisting) std::filesystem::remove(link, ec);
      } else {
        std::cout << "SKIP symlink_dest_rejected (symlink creation not permitted)\n";
      }
    }

    // 9. No pending after a failed step: after a failed afterUpdate, another
    //    afterUpdate without beforeUpdate is ignored.
    {
      const std::string name = freshName("no-pending", ++counter);
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::StepOutcome failed;
      failed.ok = false;
      failed.published = false;
      failed.rpcStatus = 7;
      a.afterUpdate(failed, nullptr, nullptr);
      check(a.steps().empty(), "no_pending_without_before");
    }

    // 11. Candidate validation BEFORE publication: a backend that reports
    //     success but returns an invalid candidate must yield !ok !published
    //     and leave all four caller state digests unchanged, with and without
    //     an observer.  The observer must see published=false and never change
    //     the returned status.
    for (int obsMode = 0; obsMode < 2; ++obsMode) {
      for (const char* kind : {"nan_last_matrix", "malformed_shape", "missing_momentum"}) {
        const std::string suffix = std::string(kind) + (obsMode ? "_with_observer" : "_no_observer");
        boundary::State state;
        state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
        state.momentum = zerosLike(state.parameters);
        state.adamM = zerosLike(state.parameters);
        state.adamV = zerosLike(state.parameters);
        float loss = 0.0f;
        TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
        phonelm::nicopedia_muon::Config updateConfig;
        updateConfig.muonLearningRate = kMuonLr;
        updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
        updateConfig.momentum = kMomentum;
        updateConfig.nesterov = kNesterov;
        updateConfig.nsSteps = kNsSteps;
        updateConfig.optimizerStep = 1;
        const std::string before = stateDigest(state);
        const std::string k = kind;
        auto dispatch = [&](const boundary::State& s, const TinyTransformerParameters& g,
                            const phonelm::nicopedia_muon::Config& c) {
          auto r = boundary::dispatchCpu(s, g, c);
          // Backend lies: success flags stay true.
          if (k == "nan_last_matrix") {
            // last of the six layer-9 matrices (ffn_w2) gets a NaN
            auto& v = r.update.parameters.layers[8].w2;
            v[v.size() - 1] = std::numeric_limits<float>::quiet_NaN();
          } else if (k == "malformed_shape") {
            r.update.parameters.layers[8].wq.resize(r.update.parameters.layers[8].wq.size() - 1);
          } else if (k == "missing_momentum") {
            r.update.muonMomentum = TinyTransformerParameters{};
          }
          return r;
        };
        RecordingObserver recorder;
        boundary::Observer* observer = obsMode ? &recorder : nullptr;
        auto outcome = boundary::runStep(state, gradient, updateConfig, 1, loss, "CPU", {},
                                         dispatch, observer);
        check(!outcome.ok && !outcome.published, "candidate_invalid_" + suffix + "_not_published");
        check(stateDigest(state) == before, "candidate_invalid_" + suffix + "_state_unchanged");
        if (obsMode) {
          check(recorder.beforeCount == 1 && recorder.afterCount == 1 &&
                !recorder.lastPublished && !recorder.lastOk && recorder.lastPostW == nullptr,
                "candidate_invalid_" + suffix + "_observer_truthful");
        }
      }
    }

    // 12. Valid candidate publishes: all four state digests change, observer
    //     sees published=true and a non-null post state; the dispatch receives
    //     a const state (cannot mutate the caller state through the view).
    {
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      const std::string before = stateDigest(state);
      RecordingObserver recorder;
      bool dispatchConst = false;
      auto dispatch = [&](const boundary::State& s, const TinyTransformerParameters& g,
                          const phonelm::nicopedia_muon::Config& c) {
        dispatchConst = std::is_const<std::remove_reference_t<decltype(s)>>::value;
        return boundary::dispatchCpu(s, g, c);
      };
      auto outcome = boundary::runStep(state, gradient, updateConfig, 1, loss, "CPU", {},
                                       dispatch, &recorder);
      check(outcome.ok && outcome.published, "candidate_valid_published");
      check(stateDigest(state) != before, "candidate_valid_state_changed");
      check(recorder.lastPublished && recorder.lastOk && recorder.lastPostW == &state.parameters,
            "candidate_valid_observer_truthful");
      check(dispatchConst, "dispatch_receives_const_state");
    }

    // 13. Staging safety: a pre-existing .tmp sentinel (file) must be refused
    //     and survive; a pre-existing .tmp directory with unrelated content
    //     must be refused and its content preserved (no recursive deletion).
    {
      const std::string name = freshName("staging-sentinel", ++counter);
      const std::filesystem::path staging = std::filesystem::path(kRoot) / (name + ".tmp");
      { std::ofstream sentinel(staging); sentinel << "SENTINEL"; }
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      boundary::runStep(
          state, gradient, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          &a);
      check(!a.finalize(), "staging_sentinel_refused");
      check(readText(staging) == "SENTINEL", "staging_sentinel_survives");
      check(!std::filesystem::exists(std::filesystem::path(kRoot) / name), "staging_sentinel_no_dest");
    }
    {
      const std::string name = freshName("staging-dir", ++counter);
      const std::filesystem::path staging = std::filesystem::path(kRoot) / (name + ".tmp");
      std::filesystem::create_directories(staging);
      { std::ofstream unrelated(staging / "unrelated.txt"); unrelated << "KEEP"; }
      capture::SyntheticCaptureAdapter a;
      require(a.initialize(kRoot, name, capture::kSyntheticMarker), "INIT_FAILED");
      boundary::State state;
      state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      state.momentum = zerosLike(state.parameters);
      state.adamM = zerosLike(state.parameters);
      state.adamV = zerosLike(state.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = 1;
      boundary::runStep(
          state, gradient, updateConfig, 1, loss, "CPU", {},
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          &a);
      check(!a.finalize(), "staging_dir_refused");
      check(std::filesystem::exists(staging / "unrelated.txt") &&
            readText(staging / "unrelated.txt") == "KEEP", "staging_dir_unrelated_survives");
      check(!std::filesystem::exists(std::filesystem::path(kRoot) / name), "staging_dir_no_dest");
    }
    // 10. Adapter determinism: re-run gives identical tensors.
    {
      const std::string name = freshName("determinism", ++counter);
      capture::SyntheticCaptureAdapter a;
      runAdapter(config, examples, name, a);
      const auto again = readTensors(std::filesystem::path(kRoot) / name);
      check(again == adapterTensors, "adapter_determinism");
    }

    std::cout << "loss1b_capture_adapter_test=" << (fails == 0 ? "PASS" : "FAIL") << " fails=" << fails << "\n";
    return fails == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "loss1b_capture_adapter_test=FAIL error=" << e.what() << "\n";
    return 1;
  }
}
