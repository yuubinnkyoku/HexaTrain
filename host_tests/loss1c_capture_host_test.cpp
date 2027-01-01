// SPDX-License-Identifier: Apache-2.0
// loss-1c offline host test for the dedicated headless capture adapter
// (Loss1cCapture) and its honest manifest schema.  The QNN/HVX execution
// itself only runs on device (see the instrumentation test); this host test
// drives the same boundary with a CPU dispatch to check the capture logic,
// the 60-tensor equivalence with loss-1a, the honest schema/provenance fields
// and the path / staging safety rules.
#include "nicopedia_loss1c_capture.h"
#include "nicopedia_muon_boundary.h"
#include "nicopedia_muon_optimizer.h"
#include "tiny_language_model_cpu.h"

#include <algorithm>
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

namespace {

using phonelm::tiny_lm::AttentionGate;
using phonelm::tiny_lm::Config;
using phonelm::qnn::TinyTransformerParameters;
namespace boundary = phonelm::nicopedia_muon_boundary;
namespace capture = phonelm::nicopedia_muon_capture;
namespace loss1c = phonelm::loss1c;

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
const std::string kHostRoot = "build/private-data/loss1c";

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
  for (std::size_t i = 0; i < d.size(); ++i) {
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

std::map<std::string, std::vector<float>> readTensors(const std::filesystem::path& dir) {
  std::map<std::string, std::vector<float>> out;
  if (!std::filesystem::exists(dir)) return out;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    if (name == "manifest.json" || entry.path().extension() != ".f32") continue;
    std::ifstream in(entry.path(), std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    require(raw.size() % 4 == 0, "LOSS1C_TENSOR_SIZE");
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

int fails = 0;
void check(bool condition, const std::string& name) {
  std::cout << (condition ? "PASS " : "FAIL ") << name << "\n";
  if (!condition) ++fails;
}

}  // namespace

int main() {
  try {
    const Config config = productionConfig();
    std::string error;
    require(phonelm::tiny_lm::validateConfig(config, &error), "LOSS1C_CONFIG:" + error);
    Stream stream;
    std::vector<Example> examples;
    for (std::uint32_t s = 0; s < kSteps; ++s) {
      auto batch = makeBatch(stream, kBatchSize);
      examples.insert(examples.end(), batch.begin(), batch.end());
    }
    std::filesystem::create_directories(kHostRoot);
    {
      std::error_code ec;
      for (const auto& entry : std::filesystem::directory_iterator(kHostRoot, ec))
        if (entry.path().filename().string().rfind("host-", 0) == 0) std::filesystem::remove_all(entry.path(), ec);
    }

    // 1. Path validation + sanitized reason codes (no path leakage).
    {
      loss1c::Loss1cCapture c;
      std::string reason;
      const std::string runUuid = "run-11111111-1111-1111-1111-111111111111";
      // host mode
      check(!c.initialize(kHostRoot, "host-x", "wrong-marker", false, &reason) && reason == loss1c::kReasonMarkerMismatch,
            "wrong_marker_reason");
      check(!c.initialize("build/private-data/other", "host-x", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonHostRootMismatch,
            "wrong_host_root_reason");
      check(!c.initialize(kHostRoot, "../escape", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonTraversal,
            "traversal_reason");
      check(!c.initialize(kHostRoot, "a/b", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonTraversal,
            "slash_reason");
      check(!c.initialize("/abs/host", "host-x", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonHostRootAbsolute,
            "host_absolute_reason");
      check(!c.initialize(kHostRoot, "bad name", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonOutputNameInvalid,
            "host_bad_name_reason");
      // device mode: exact approved anchor only, fixed no_backup/loss1c child, run-<uuid> output
      check(!c.initialize("build/private-data/loss1c", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotApproved,
            "device_relative_anchor_reason");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm/files/loss1c", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotApproved,
            "device_child_as_anchor_rejected");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm/", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotApproved,
            "device_trailing_slash_rejected");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm/../com.yuubinnkyoku.phonelm", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonTraversal,
            "device_traversal_reason");
      check(!c.initialize("/data/user/0/other.pkg", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotApproved,
            "device_other_pkg_anchor_reason");
      check(!c.initialize("/data/data/com.yuubinnkyoku.phonelm.extra", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotApproved,
            "device_prefix_anchor_reason");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm", "run-x", loss1c::kMarker, true, &reason) && reason == loss1c::kReasonUuidInvalid,
            "device_uuid_invalid_reason");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm", "run-11111111-1111-1111-1111-11111111111Z", loss1c::kMarker, true, &reason) && reason == loss1c::kReasonUuidInvalid,
            "device_uuid_uppercase_rejected");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm", "../escape", loss1c::kMarker, true, &reason) && reason == loss1c::kReasonTraversal,
            "device_uuid_traversal_reason");
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm", runUuid, "wrong", true, &reason) && reason == loss1c::kReasonMarkerMismatch,
            "device_marker_reason");
      // pure lexical decision helper (host-testable, no fs access)
      check(std::string(loss1c::classifyCapturePath("/data/user/0/com.yuubinnkyoku.phonelm", runUuid, loss1c::kMarker, true)) == loss1c::kReasonOk,
            "classify_anchor_user_ok");
      check(std::string(loss1c::classifyCapturePath("/data/data/com.yuubinnkyoku.phonelm", runUuid, loss1c::kMarker, true)) == loss1c::kReasonOk,
            "classify_anchor_data_ok");
      check(std::string(loss1c::classifyCapturePath(kHostRoot, "host-x", loss1c::kMarker, false)) == loss1c::kReasonOk,
            "classify_host_ok");
      // device anchor approved but not a directory on the host -> ANCHOR_NOT_DIRECTORY (no path leakage)
      check(!c.initialize("/data/user/0/com.yuubinnkyoku.phonelm", runUuid, loss1c::kMarker, true, &reason) && reason == loss1c::kReasonAnchorNotDirectory,
            "device_anchor_not_directory_reason");
      // stale destination (host mode)
      std::filesystem::create_directories(std::filesystem::path(kHostRoot) / "host-stale-1");
      check(!c.initialize(kHostRoot, "host-stale-1", loss1c::kMarker, false, &reason) && reason == loss1c::kReasonStaleDest,
            "host_stale_dest_reason");
      std::filesystem::remove_all(std::filesystem::path(kHostRoot) / "host-stale-1");
      // reason codes never contain a path separator
      check(reason.find('/') == std::string::npos && reason.find('\\') == std::string::npos, "reason_code_no_path");
    }

    // 2. Capture path (CPU dispatch through the shared boundary) and honest schema.
    const std::string name = "host-ok-1";
    loss1c::Loss1cCapture capture;
    require(capture.initialize(kHostRoot, name, loss1c::kMarker, false), "LOSS1C_INIT");
    boundary::State state;
    state.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
    state.momentum = zerosLike(state.parameters);
    state.adamM = zerosLike(state.parameters);
    state.adamV = zerosLike(state.parameters);
    std::vector<std::vector<float>> directPostW;
    for (std::uint32_t step = 1; step <= kSteps; ++step) {
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, step, state.parameters, &loss);
      phonelm::nicopedia_muon::Config updateConfig;
      updateConfig.muonLearningRate = kMuonLr;
      updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
      updateConfig.momentum = kMomentum;
      updateConfig.nesterov = kNesterov;
      updateConfig.nsSteps = kNsSteps;
      updateConfig.optimizerStep = step;
      std::vector<std::uint32_t> batchIds;
      for (std::uint32_t b = 0; b < kBatchSize; ++b) batchIds.push_back((step - 1) * kBatchSize + b);
      const auto outcome = boundary::runStep(
          state, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", batchIds,
          [&](const boundary::State& s, const TinyTransformerParameters& g,
              const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
          &capture);
      require(outcome.ok && outcome.published, "LOSS1C_RUNSTEP");
      loss1c::QnnStatus qs;
      qs.prepared = true;
      qs.executed = true;
      qs.appReadValidated = true;
      qs.exampleCount = int(kBatchSize);
      qs.exampleLossFinite.assign(kBatchSize, true);
      qs.exampleGradientFinite.assign(kBatchSize, true);
      qs.exampleOutputFinite.assign(kBatchSize, true);
      qs.batchLossFinite = true;
      qs.batchGradientFinite = true;
      qs.updatedStateFinite = true;
      qs.backend = "QNN_HTP+HVX_W8";
      loss1c::HvxStatus hs;
      hs.rpcStatus = 0;
      hs.fallback = false;
      hs.outputFinite = true;
      hs.kernelStatus = 0;
      hs.workerCount = 8;
      hs.workerCountDim = 8;
      hs.nsSteps = 5;
      hs.workerIdentityOk = true;
      hs.ok = true;
      capture.setStepStatus(capture.steps().size() - 1, qs, hs);
    }
    require(capture.finalize("host-test"), "LOSS1C_FINALIZE");
    const auto tensors = readTensors(std::filesystem::path(kHostRoot) / name);
    check(tensors.size() == 60, "loss1c_tensor_count_60");
    const std::string manifest = readText(std::filesystem::path(kHostRoot) / name / "manifest.json");
    check(manifest.find("\"schema\": \"loss1c.headless_capture.v1\"") != std::string::npos, "schema_loss1c");
    check(manifest.find("\"host_only\": true") != std::string::npos, "flag_host_only_true_host_fake");
    check(manifest.find("\"qnn_evidence\": false") != std::string::npos, "flag_qnn_evidence_false_host_fake");
    check(manifest.find("\"synthetic_only\": true") != std::string::npos, "flag_synthetic_only_true");
    check(manifest.find("\"qnn\": {\"prepared\": true") != std::string::npos, "qnn_status_recorded");
    check(manifest.find("\"hvx\": {\"rpc_status\": 0") != std::string::npos, "hvx_status_recorded");
    check(manifest.find("\"worker_count\": 8") != std::string::npos, "hvx_worker_identity_recorded");
    check(manifest.find("\"worker_identity_ok\": true") != std::string::npos, "hvx_worker_identity_ok");
    check(manifest.find("\"backend\": \"QNN_HTP+HVX_W8\"") != std::string::npos, "actual_backend_recorded");
    check(manifest.find("\"seed\": 1") != std::string::npos, "provenance_seed");
    check(manifest.find("\"published\": true") != std::string::npos, "published_true");
    check(manifest.find("\"capture_failed\": false") != std::string::npos, "capture_failed_false");

    // 3. 60 tensors equal the loss-1a manifest (when present).
    {
      std::ifstream in("build/private-data/loss1a/manifest.json");
      if (in) {
        std::stringstream buffer;
        buffer << in.rdbuf();
        const std::string a = buffer.str();
        // Compare the digest of step1.pre_w.wq against loss-1a's manifest.
        std::ifstream in2(std::filesystem::path(kHostRoot) / name / "manifest.json");
        std::stringstream buffer2;
        buffer2 << in2.rdbuf();
        const std::string b = buffer2.str();
        int matched = 0;
        for (std::size_t pos = 0; (pos = a.find("\"sha256\": \"", pos)) != std::string::npos; pos += 11) {
          const std::string digest = a.substr(pos + 11, 64);
          if (b.find(digest) != std::string::npos) ++matched;
        }
        check(matched == 60, "loss1c_60_digests_equal_loss1a");
      } else {
        std::cout << "SKIP loss1c_60_digests_equal_loss1a (loss1a manifest absent)\n";
      }
    }

    // 4. Reused destination rejected.
    {
      loss1c::Loss1cCapture c;
      check(!c.initialize(kHostRoot, name, loss1c::kMarker, false), "reuse_destination_rejected");
    }

    // 5. Capture-side validation failure keeps published true and does not
    //    record post state.
    {
      const std::string badName = "host-capture-fail-1";
      loss1c::Loss1cCapture c;
      require(c.initialize(kHostRoot, badName, loss1c::kMarker, false), "LOSS1C_INIT_BAD");
      boundary::State s2;
      s2.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      s2.momentum = zerosLike(s2.parameters);
      s2.adamM = zerosLike(s2.parameters);
      s2.adamV = zerosLike(s2.parameters);
      float loss = 0.0f;
      TinyTransformerParameters gradient = batchGradient(config, examples, 1, s2.parameters, &loss);
      boundary::StepInput input;
      input.preW = &s2.parameters;
      input.preMomentum = &s2.momentum;
      input.gradient = &gradient;
      input.step = 1;
      input.loss = loss;
      input.backend = "QNN_HTP+HVX_W8";
      c.beforeUpdate(input);
      boundary::StepOutcome outcome;
      outcome.ok = true;
      outcome.published = true;
      TinyTransformerParameters badPost = s2.parameters;
      badPost.layers[8].w2[badPost.layers[8].w2.size() - 1] = std::numeric_limits<float>::quiet_NaN();
      c.afterUpdate(outcome, &badPost, &s2.momentum);
      // finalize must refuse a capture with a failed capture step and publish
      // nothing (no output directory).
      check(!c.finalize("host-test"), "capture_failed_finalize_refused");
      check(!std::filesystem::exists(std::filesystem::path(kHostRoot) / badName), "capture_failed_no_output");
    }

    // 6. Negative: 1 bad example of 8 (per-example flag false) -> finalize refuses.
    {
      const std::string badName = "host-bad-example-1";
      loss1c::Loss1cCapture c;
      require(c.initialize(kHostRoot, badName, loss1c::kMarker, false), "LOSS1C_INIT_BAD_EX");
      boundary::State s2;
      s2.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      s2.momentum = zerosLike(s2.parameters);
      s2.adamM = zerosLike(s2.parameters);
      s2.adamV = zerosLike(s2.parameters);
      for (std::uint32_t step = 1; step <= kSteps; ++step) {
        float loss = 0.0f;
        TinyTransformerParameters gradient = batchGradient(config, examples, step, s2.parameters, &loss);
        phonelm::nicopedia_muon::Config updateConfig;
        updateConfig.muonLearningRate = kMuonLr;
        updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
        updateConfig.momentum = kMomentum;
        updateConfig.nesterov = kNesterov;
        updateConfig.nsSteps = kNsSteps;
        updateConfig.optimizerStep = step;
        const auto outcome = boundary::runStep(
            s2, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", {},
            [&](const boundary::State& s, const TinyTransformerParameters& g,
                const phonelm::nicopedia_muon::Config& cc) { return boundary::dispatchCpu(s, g, cc); },
            &c);
        require(outcome.ok && outcome.published, "LOSS1C_BAD_EX_RUNSTEP");
        loss1c::QnnStatus qs;
        qs.prepared = true;
        qs.executed = true;
        qs.appReadValidated = true;
        qs.exampleCount = int(kBatchSize);
        qs.exampleLossFinite.assign(kBatchSize, true);
        qs.exampleGradientFinite.assign(kBatchSize, true);
        qs.exampleOutputFinite.assign(kBatchSize, true);
        if (step == 1) qs.exampleGradientFinite[3] = false;  // 1 bad example of 8
        qs.batchLossFinite = true;
        qs.batchGradientFinite = true;
        qs.updatedStateFinite = true;
        qs.backend = "QNN_HTP+HVX_W8";
        loss1c::HvxStatus hs;
        hs.workerCount = 8;
        hs.workerCountDim = 8;
        hs.nsSteps = 5;
        hs.workerIdentityOk = true;
        hs.ok = true;
        c.setStepStatus(c.steps().size() - 1, qs, hs);
      }
      check(!c.finalize("host-test"), "bad_example_of_8_finalize_refused");
      check(!std::filesystem::exists(std::filesystem::path(kHostRoot) / badName), "bad_example_of_8_no_output");
    }

    // 7. Negative: one failed step (step 2 not published) -> finalize refuses.
    {
      const std::string badName = "host-failed-step-1";
      loss1c::Loss1cCapture c;
      require(c.initialize(kHostRoot, badName, loss1c::kMarker, false), "LOSS1C_INIT_FAILED_STEP");
      boundary::State s2;
      s2.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      s2.momentum = zerosLike(s2.parameters);
      s2.adamM = zerosLike(s2.parameters);
      s2.adamV = zerosLike(s2.parameters);
      for (std::uint32_t step = 1; step <= kSteps; ++step) {
        float loss = 0.0f;
        TinyTransformerParameters gradient = batchGradient(config, examples, step, s2.parameters, &loss);
        phonelm::nicopedia_muon::Config updateConfig;
        updateConfig.muonLearningRate = kMuonLr;
        updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
        updateConfig.momentum = kMomentum;
        updateConfig.nesterov = kNesterov;
        updateConfig.nsSteps = kNsSteps;
        updateConfig.optimizerStep = step;
        const auto outcome = boundary::runStep(
            s2, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", {},
            [&](const boundary::State& s, const TinyTransformerParameters& g,
                const phonelm::nicopedia_muon::Config& cc) {
              if (step == 2) {
                boundary::BackendResult r;
                r.earlyFailure = true;
                r.error = "INJECTED_STEP2_FAILURE";
                return r;
              }
              return boundary::dispatchCpu(s, g, cc);
            },
            &c);
        loss1c::QnnStatus qs;
        qs.prepared = true;
        qs.executed = true;
        qs.appReadValidated = true;
        qs.exampleCount = int(kBatchSize);
        qs.exampleLossFinite.assign(kBatchSize, true);
        qs.exampleGradientFinite.assign(kBatchSize, true);
        qs.exampleOutputFinite.assign(kBatchSize, true);
        qs.batchLossFinite = true;
        qs.batchGradientFinite = true;
        qs.updatedStateFinite = true;
        qs.backend = "QNN_HTP+HVX_W8";
        loss1c::HvxStatus hs;
        hs.workerCount = 8;
        hs.workerCountDim = 8;
        hs.nsSteps = 5;
        hs.workerIdentityOk = true;
        hs.ok = true;
        c.setStepStatus(c.steps().size() - 1, qs, hs);
        if (step == 2) check(!outcome.ok && !outcome.published, "failed_step2_not_published");
      }
      check(!c.finalize("host-test"), "failed_step_finalize_refused");
      check(!std::filesystem::exists(std::filesystem::path(kHostRoot) / badName), "failed_step_no_output");
    }

    // 8. Negative: invalid flags (qnn app_read_validated false / hvx identity
    //    false / ns_steps != 5) -> finalize refuses.
    for (const char* kind : {"app_read", "worker_identity", "ns_steps"}) {
      const std::string badName = std::string("host-bad-flag-") + kind + "-1";
      loss1c::Loss1cCapture c;
      require(c.initialize(kHostRoot, badName, loss1c::kMarker, false), "LOSS1C_INIT_BAD_FLAG");
      boundary::State s2;
      s2.parameters = phonelm::tiny_lm::initialParameters(config, kSeed);
      s2.momentum = zerosLike(s2.parameters);
      s2.adamM = zerosLike(s2.parameters);
      s2.adamV = zerosLike(s2.parameters);
      for (std::uint32_t step = 1; step <= kSteps; ++step) {
        float loss = 0.0f;
        TinyTransformerParameters gradient = batchGradient(config, examples, step, s2.parameters, &loss);
        phonelm::nicopedia_muon::Config updateConfig;
        updateConfig.muonLearningRate = kMuonLr;
        updateConfig.auxiliaryAdamLearningRate = kAuxAdamLr;
        updateConfig.momentum = kMomentum;
        updateConfig.nesterov = kNesterov;
        updateConfig.nsSteps = kNsSteps;
        updateConfig.optimizerStep = step;
        boundary::runStep(
            s2, gradient, updateConfig, int(step), loss, "QNN_HTP+HVX_W8", {},
            [&](const boundary::State& s, const TinyTransformerParameters& g,
                const phonelm::nicopedia_muon::Config& cc) { return boundary::dispatchCpu(s, g, cc); },
            &c);
        loss1c::QnnStatus qs;
        qs.prepared = true;
        qs.executed = true;
        qs.appReadValidated = true;
        qs.exampleCount = int(kBatchSize);
        qs.exampleLossFinite.assign(kBatchSize, true);
        qs.exampleGradientFinite.assign(kBatchSize, true);
        qs.exampleOutputFinite.assign(kBatchSize, true);
        qs.batchLossFinite = true;
        qs.batchGradientFinite = true;
        qs.updatedStateFinite = true;
        qs.backend = "QNN_HTP+HVX_W8";
        loss1c::HvxStatus hs;
        hs.workerCount = 8;
        hs.workerCountDim = 8;
        hs.nsSteps = 5;
        hs.workerIdentityOk = true;
        hs.ok = true;
        if (step == 2) {
          if (std::string(kind) == "app_read") qs.appReadValidated = false;
          if (std::string(kind) == "worker_identity") { hs.workerCount = 7; hs.workerIdentityOk = false; }
          if (std::string(kind) == "ns_steps") hs.nsSteps = 4;
        }
        c.setStepStatus(c.steps().size() - 1, qs, hs);
      }
      check(!c.finalize("host-test"), std::string("bad_flag_") + kind + "_finalize_refused");
      check(!std::filesystem::exists(std::filesystem::path(kHostRoot) / badName),
            std::string("bad_flag_") + kind + "_no_output");
    }

    std::cout << "loss1c_capture_host_test=" << (fails == 0 ? "PASS" : "FAIL") << " fails=" << fails << "\n";
    return fails == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "loss1c_capture_host_test=FAIL error=" << e.what() << "\n";
    return 1;
  }
}
