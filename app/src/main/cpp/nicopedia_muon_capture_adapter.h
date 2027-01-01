// SPDX-License-Identifier: Apache-2.0
// loss-1b: opt-in, debug-only capture adapter for the shared Muon boundary in
// app/src/main/cpp/qnn/qnn_transformer_training.cpp (nicopediaMuonHybridTraining).
//
// This header is GUARDED OFF BY DEFAULT.  Production builds do not define
// NICOPEDIA_MUON_CAPTURE_HOOK, so every hook is compiled to a no-op and no
// production path, data access or file write happens.  Only a dedicated
// offline synthetic test defines the macro, calls armForSyntheticTest() with
// the fixed synthetic marker and drives the hooks around the production update
// boundary.  The adapter refuses to arm for anything but that synthetic
// fixture; user gradients are never dumped.
//
// Reuses the loss-1a roles/schema (pre_w, pre_momentum, gradient, post_w,
// post_momentum; 6 SSOT Muon matrices of zero-based layer 9; schema
// "loss1a.host_capture.v1") and adds the boundary metadata: step schedule
// effective learning rates, backend, RPC/fallback/finite status and
// publication flag.  On a failed RPC / nonfinite / fallback update the adapter
// does NOT publish post-state (no post_w / post_momentum tensors are written;
// the step is recorded as failed).
#pragma once

#ifndef NICOPEDIA_MUON_CAPTURE_HOOK
#define NICOPEDIA_MUON_CAPTURE_HOOK 0
#endif

#include "qnn/qnn_runtime.h"
#include "nicopedia_muon_optimizer.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace phonelm::nicopedia_muon_capture {

inline constexpr const char* kSchema = "loss1a.host_capture.v1";
inline constexpr const char* kSyntheticMarker = "loss1b-synthetic-x0-20270102";
inline constexpr std::uint32_t kCaptureLayer = 9;

struct StepInfo {
  int step = 0;
  std::vector<std::uint32_t> batchIds;
  float loss = 0.0f;
  float muonLearningRate = 0.0f;
  float auxiliaryAdamLearningRate = 0.0f;
  float momentum = 0.95f;
  bool nesterov = true;
  std::uint32_t nsSteps = 5;
  std::uint64_t optimizerStep = 1;
  const char* backend = "CPU";
};

struct UpdateStatus {
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  bool updateError = false;
  bool healthOk = true;
  bool published = false;
};

inline std::string sha256Hex(const std::vector<std::uint8_t>& input) {
  static constexpr std::array<std::uint32_t, 64> k = {
      0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
      0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
      0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
      0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
      0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
      0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
      0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
      0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
  auto rotr = [](std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32u - n)); };
  std::vector<std::uint8_t> bytes = input;
  const std::uint64_t bitLength = std::uint64_t(bytes.size()) * 8u;
  bytes.push_back(0x80u);
  while ((bytes.size() % 64u) != 56u) bytes.push_back(0);
  for (int shift = 56; shift >= 0; shift -= 8)
    bytes.push_back(std::uint8_t((bitLength >> shift) & 0xffu));
  std::array<std::uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                    0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                    0x1f83d9abu, 0x5be0cd19u};
  for (std::size_t block = 0; block < bytes.size(); block += 64) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(bytes[block + 4 * i]) << 24) |
             (std::uint32_t(bytes[block + 4 * i + 1]) << 16) |
             (std::uint32_t(bytes[block + 4 * i + 2]) << 8) |
             std::uint32_t(bytes[block + 4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (std::size_t i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (const std::uint32_t value : h) out << std::setw(8) << value;
  return out.str();
}

inline std::string writeFloat32Le(const std::filesystem::path& path,
                                  const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t bits = 0;
    static_assert(sizeof(float) == sizeof(std::uint32_t), "float32 required");
    std::memcpy(&bits, &values[i], sizeof(bits));
    bytes[4 * i + 0] = std::uint8_t(bits & 0xffu);
    bytes[4 * i + 1] = std::uint8_t((bits >> 8) & 0xffu);
    bytes[4 * i + 2] = std::uint8_t((bits >> 16) & 0xffu);
    bytes[4 * i + 3] = std::uint8_t((bits >> 24) & 0xffu);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("LOSS1B_WRITE_OPEN_FAILED");
  if (!bytes.empty())
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("LOSS1B_WRITE_FAILED");
  return sha256Hex(bytes);
}

struct TensorRecord {
  std::string name;
  std::string file;
  std::string role;
  std::string suffix;
  std::uint32_t layer = 0;
  std::vector<std::uint32_t> shape;
  std::uint32_t fanOut = 0;
  std::uint32_t fanIn = 0;
  std::size_t offset = 0;
  std::size_t bytes = 0;
  std::string sha256;
};

// Layer 9 six SSOT MUON matrices (names/shapes/fan axes from parameterMetadata).
struct LayerMatrix {
  std::string suffix;
  std::vector<std::uint32_t> shape;
  std::uint32_t fanOut = 0;
  std::uint32_t fanIn = 0;
  const std::vector<float>* values = nullptr;
};

inline std::vector<LayerMatrix> layerNineMuon(const qnn::TinyTransformerParameters& parameters) {
  std::vector<LayerMatrix> out;
  for (const auto& info : phonelm::tiny_lm::parameterRegistry(parameters)) {
    if (info.role != phonelm::tiny_lm::ParameterRole::MUON) continue;
    if (info.placement != phonelm::tiny_lm::ParameterPlacement::PER_LAYER) continue;
    if (info.name.rfind("layer_009.", 0) != 0) continue;
    LayerMatrix m;
    m.suffix = std::string(info.suffix);
    m.shape = info.shape;
    m.fanOut = info.fanOut;
    m.fanIn = info.fanIn;
    m.values = info.values;
    out.push_back(std::move(m));
  }
  return out;
}

struct StepRecord {
  int step = 0;
  std::vector<std::uint32_t> batchIds;
  float loss = 0.0f;
  float muonLearningRate = 0.0f;
  float auxiliaryAdamLearningRate = 0.0f;
  float momentum = 0.95f;
  bool nesterov = true;
  std::uint32_t nsSteps = 5;
  std::uint64_t optimizerStep = 1;
  std::string backend;
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  bool updateError = false;
  bool healthOk = true;
  bool published = false;
  bool failed = false;
  struct Matrix {
    std::string suffix;
    std::vector<std::uint32_t> shape;
    std::uint32_t fanOut = 0;
    std::uint32_t fanIn = 0;
    std::vector<float> preW, preMomentum, gradient, postW, postMomentum;
    bool hasPost = false;
  };
  std::vector<Matrix> matrices;
  std::vector<TensorRecord> records;
};

class Adapter {
 public:
  static Adapter& instance() {
    static Adapter adapter;
    return adapter;
  }

  bool armed() const { return armed_; }
  const std::string& outputDir() const { return outputDir_; }
  int layer() const { return layer_; }

  // Only the dedicated synthetic test may arm this.  Returns false unless the
  // compile-time hook is enabled, the marker is the fixed synthetic marker,
  // the layer is 9, and the output directory is the dedicated loss1b dir.
  bool armForSyntheticTest(const std::string& dir, const std::string& syntheticMarker) {
#if !NICOPEDIA_MUON_CAPTURE_HOOK
    (void)dir; (void)syntheticMarker;
    return false;
#else
    if (syntheticMarker != kSyntheticMarker) return false;
    if (dir.find("loss1b") == std::string::npos) return false;
    outputDir_ = dir;
    layer_ = int(kCaptureLayer);
    steps_.clear();
    pending_.reset();
    armed_ = true;
    return true;
#endif
  }

  void disarm() {
    armed_ = false;
    pending_.reset();
    steps_.clear();
  }

  // Pre-dispatch hook: captures pre-update W, pre-update momentum and the
  // actual gradient consumed, at the shared boundary before the backend
  // dispatch.  No-op unless armed.
  void beforeUpdate(const qnn::TinyTransformerParameters& preW,
                    const qnn::TinyTransformerParameters& preMomentum,
                    const qnn::TinyTransformerParameters& gradient,
                    const StepInfo& info) {
#if NICOPEDIA_MUON_CAPTURE_HOOK
    if (!armed_) return;
    auto pending = std::make_shared<StepRecord>();
    pending->step = info.step;
    pending->batchIds = info.batchIds;
    pending->loss = info.loss;
    pending->muonLearningRate = info.muonLearningRate;
    pending->auxiliaryAdamLearningRate = info.auxiliaryAdamLearningRate;
    pending->momentum = info.momentum;
    pending->nesterov = info.nesterov;
    pending->nsSteps = info.nsSteps;
    pending->optimizerStep = info.optimizerStep;
    pending->backend = info.backend ? info.backend : "";
    const auto pre = layerNineMuon(preW);
    const auto pm = layerNineMuon(preMomentum);
    const auto g = layerNineMuon(gradient);
    if (pre.size() != 6 || pm.size() != 6 || g.size() != 6) return;
    for (std::size_t i = 0; i < pre.size(); ++i) {
      StepRecord::Matrix m;
      m.suffix = pre[i].suffix;
      m.shape = pre[i].shape;
      m.fanOut = pre[i].fanOut;
      m.fanIn = pre[i].fanIn;
      m.preW = *pre[i].values;
      m.preMomentum = *pm[i].values;
      m.gradient = *g[i].values;
      pending->matrices.push_back(std::move(m));
    }
    pending_ = std::move(pending);
#else
    (void)preW; (void)preMomentum; (void)gradient; (void)info;
#endif
  }

  // Post-update hook: captures the validated post state only.  On a failed
  // RPC / nonfinite / fallback update the post state is NOT published.
  void afterUpdate(const qnn::TinyTransformerParameters& postW,
                   const qnn::TinyTransformerParameters& postMomentum,
                   const UpdateStatus& status) {
#if NICOPEDIA_MUON_CAPTURE_HOOK
    if (!armed_ || !pending_) return;
    StepRecord& s = *pending_;
    s.rpcStatus = status.rpcStatus;
    s.fallback = status.fallback;
    s.outputFinite = status.outputFinite;
    s.updateError = status.updateError;
    s.healthOk = status.healthOk;
    s.published = status.published;
    s.failed = status.rpcStatus != 0 || status.fallback || !status.outputFinite ||
               status.updateError || !status.healthOk || !status.published;
    if (!s.failed) {
      const auto post = layerNineMuon(postW);
      const auto postM = layerNineMuon(postMomentum);
      if (post.size() == 6 && postM.size() == 6) {
        for (std::size_t i = 0; i < post.size(); ++i) {
          if (post[i].suffix != s.matrices[i].suffix) { s.failed = true; break; }
          s.matrices[i].postW = *post[i].values;
          s.matrices[i].postMomentum = *postM[i].values;
          s.matrices[i].hasPost = true;
        }
      } else {
        s.failed = true;
      }
    }
    steps_.push_back(std::move(s));
    pending_.reset();
#else
    (void)postW; (void)postMomentum; (void)status;
#endif
  }

  const std::vector<StepRecord>& steps() const { return steps_; }

  // Write the captured step tensors + manifest to the armed output directory.
  void finalize() {
#if NICOPEDIA_MUON_CAPTURE_HOOK
    if (!armed_ || steps_.empty()) return;
    std::filesystem::create_directories(outputDir_);
    for (auto& s : steps_) {
      for (auto& m : s.matrices) {
        const std::array<std::pair<const char*, const std::vector<float>*>, 5> roles = {{
            {"pre_w", &m.preW}, {"pre_momentum", &m.preMomentum},
            {"gradient", &m.gradient}, {"post_w", &m.postW},
            {"post_momentum", &m.postMomentum}}};
        for (std::size_t r = 0; r < roles.size(); ++r) {
          const char* role = roles[r].first;
          if ((std::string(role) == "post_w" || std::string(role) == "post_momentum") && !m.hasPost)
            continue;  // failed update: never publish post-state
          const std::string base = "step" + std::to_string(s.step) + "." + role + "." + m.suffix;
          const std::string file = base + ".f32";
          TensorRecord rec;
          rec.name = base;
          rec.file = file;
          rec.role = role;
          rec.suffix = m.suffix;
          rec.layer = std::uint32_t(layer_);
          rec.shape = m.shape;
          rec.fanOut = m.fanOut;
          rec.fanIn = m.fanIn;
          rec.offset = 0;
          rec.bytes = roles[r].second->size() * sizeof(float);
          rec.sha256 = writeFloat32Le(std::filesystem::path(outputDir_) / file, *roles[r].second);
          s.records.push_back(std::move(rec));
        }
      }
    }
    std::ofstream out(std::filesystem::path(outputDir_) / "manifest.json", std::ios::trunc);
    if (!out) throw std::runtime_error("LOSS1B_MANIFEST_OPEN");
    out << "{\n";
    out << "  \"schema\": \"" << kSchema << "\",\n";
    out << "  \"flags\": {\"python_replay\": true, \"qnn_comparison\": false, \"numerical_terminal\": false, \"host_only\": true, \"qnn_evidence\": false, \"capture_adapter\": true, \"synthetic_only\": true},\n";
    out << "  \"capture_adapter\": {\"hook_macro\": " << NICOPEDIA_MUON_CAPTURE_HOOK
        << ", \"boundary\": \"qnn_transformer_training.cpp:nicopediaMuonHybridTraining\", \"pre_dispatch\": true, \"post_update_validated_before_publication\": true, \"synthetic_marker\": \"" << kSyntheticMarker << "\", \"layer_zero_based\": " << layer_ << "},\n";
    out << "  \"steps\": [\n";
    for (std::size_t si = 0; si < steps_.size(); ++si) {
      const auto& s = steps_[si];
      out << "    {\"step\": " << s.step << ", \"batch_ids\": [";
      for (std::size_t i = 0; i < s.batchIds.size(); ++i) out << (i ? ", " : "") << s.batchIds[i];
      out << "], \"loss\": " << std::setprecision(10) << s.loss
          << ", \"effective_lr\": {\"muon\": " << s.muonLearningRate
          << ", \"aux_adam\": " << s.auxiliaryAdamLearningRate
          << ", \"momentum\": " << s.momentum << ", \"nesterov\": " << (s.nesterov ? "true" : "false")
          << ", \"ns_steps\": " << s.nsSteps << ", \"optimizer_step\": " << s.optimizerStep
          << ", \"backend\": \"" << s.backend << "\"}"
          << ", \"status\": {\"rpc_status\": " << s.rpcStatus
          << ", \"fallback\": " << (s.fallback ? "true" : "false")
          << ", \"output_finite\": " << (s.outputFinite ? "true" : "false")
          << ", \"update_error\": " << (s.updateError ? "true" : "false")
          << ", \"health_ok\": " << (s.healthOk ? "true" : "false")
          << ", \"published\": " << (s.published ? "true" : "false")
          << ", \"failed\": " << (s.failed ? "true" : "false")
          << ", \"post_state_recorded\": " << (s.failed ? "false" : "true") << "}"
          << ", \"tensors\": [\n";
      for (std::size_t ti = 0; ti < s.records.size(); ++ti) {
        const auto& r = s.records[ti];
        if (ti) out << ",\n";
        out << "      {\"name\": \"" << r.name << "\", \"file\": \"" << r.file
            << "\", \"role\": \"" << r.role << "\", \"suffix\": \"" << r.suffix
            << "\", \"layer\": " << r.layer << ", \"shape\": [";
        for (std::size_t i = 0; i < r.shape.size(); ++i) out << (i ? ", " : "") << r.shape[i];
        out << "], \"fan_out\": " << r.fanOut << ", \"fan_in\": " << r.fanIn
            << ", \"elements\": " << (r.bytes / 4) << ", \"offset\": " << r.offset
            << ", \"bytes\": " << r.bytes << ", \"sha256\": \"" << r.sha256 << "\"}";
      }
      out << "\n    ]}" << (si + 1 < steps_.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    if (!out) throw std::runtime_error("LOSS1B_MANIFEST_WRITE");
#else
    (void)0;
#endif
  }

 private:
  bool armed_ = false;
  std::string outputDir_;
  int layer_ = int(kCaptureLayer);
  struct PendingHolder {
    StepRecord value;
  };
  std::shared_ptr<StepRecord> pending_;
  std::vector<StepRecord> steps_;
};

}  // namespace phonelm::nicopedia_muon_capture
