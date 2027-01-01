// SPDX-License-Identifier: Apache-2.0
// loss-1b: explicit per-run, synthetic-only capture adapter for the shared
// optimizer boundary (phonelm::nicopedia_muon_boundary).
//
// There is NO global singleton and NO ambient hook in ordinary production
// training: the adapter is a plain per-run object that a dedicated synthetic
// host/test path constructs and passes explicitly to
// nicopedia_muon_boundary::runStep.  Production code never references it.
//
// The adapter only writes under the fixed private root
// "build/private-data/loss1b"; it rejects traversal components, symlinks and
// reused destinations.  It records the pre-update W / momentum / gradient and
// the validated post-update state for the six SSOT Muon matrices of layer 9
// (zero-based), reusing the loss-1a roles and schema.  Post data is
// all-or-nothing: every one of the six matrices must pass shape, suffix,
// fan-axis and finite validation, otherwise the whole step is recorded as
// failed and no post tensors are written.  A failed step never leaves pending
// state and never publishes post data.
#pragma once

#include "nicopedia_muon_boundary.h"
#include "nicopedia_muon_optimizer.h"
#include "qnn/qnn_runtime.h"

#include <array>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace phonelm::nicopedia_muon_capture {

inline constexpr const char* kSchema = "loss1a.host_capture.v1";
inline constexpr const char* kSyntheticMarker = "loss1b-synthetic-x0-20270102";
inline constexpr std::uint32_t kCaptureLayer = 9;
inline constexpr const char* kFixedPrivateRoot = "build/private-data/loss1b";
inline constexpr std::array<const char*, 6> kSuffixOrder = {"wq", "wk", "wv",
                                                           "wo", "ffn_w1", "ffn_w2"};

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
  out.flush();
  const bool wrote = out.good();
  out.close();
  if (!wrote || out.fail()) throw std::runtime_error("LOSS1B_WRITE_FAILED");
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

inline bool finiteVector(const std::vector<float>& values) {
  for (const float v : values)
    if (!std::isfinite(v)) return false;
  return true;
}

// Validate the six layer-9 matrices: exactly the expected suffixes in order,
// non-empty shapes consistent with fan axes, and finite values.
inline bool validLayerNine(const std::vector<LayerMatrix>& matrices) {
  if (matrices.size() != kSuffixOrder.size()) return false;
  for (std::size_t i = 0; i < matrices.size(); ++i) {
    if (matrices[i].suffix != kSuffixOrder[i]) return false;
    if (matrices[i].shape.size() != 2) return false;
    if (matrices[i].values == nullptr) return false;
    if (matrices[i].values->size() !=
        std::size_t(matrices[i].shape[0]) * std::size_t(matrices[i].shape[1])) return false;
    if (!finiteVector(*matrices[i].values)) return false;
  }
  return true;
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
  // Set when the step itself was published/ok but the capture-side post
  // validation failed (e.g. a bad final matrix).  Kept separate from the
  // truthful publication status (`published`).
  bool captureFailed = false;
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

// Explicit per-run synthetic capture adapter.  Construct with the fixed
// private root, the synthetic marker and a fresh output name; never a global.
class SyntheticCaptureAdapter final : public phonelm::nicopedia_muon_boundary::Observer {
 public:
  // Returns false (and leaves the adapter unusable) unless the marker is the
  // fixed synthetic marker and the destination is a fresh directory strictly
  // inside the fixed private root, with no traversal and no symlink.
  bool initialize(const std::string& root, const std::string& outputName,
                  const std::string& syntheticMarker) {
    if (syntheticMarker != kSyntheticMarker) return false;
    if (outputName.empty() || outputName.find("..") != std::string::npos ||
        outputName.find('/') != std::string::npos || outputName.find('\\') != std::string::npos)
      return false;
    const std::filesystem::path rootPath = std::filesystem::path(root).lexically_normal();
    if (rootPath != std::filesystem::path(kFixedPrivateRoot)) return false;
    // Reject symlinks anywhere on the root path (and its existing ancestors).
    if (hasSymlinkComponent(rootPath)) return false;
    const std::filesystem::path dest = rootPath / outputName;
    if (hasSymlinkComponent(dest)) return false;
    // Reject a reused destination (existing file or directory).
    std::error_code ec;
    if (std::filesystem::exists(dest, ec)) return false;
    root_ = rootPath;
    dest_ = dest;
    outputName_ = outputName;
    ready_ = true;
    steps_.clear();
    pending_.reset();
    return true;
  }

  bool ready() const { return ready_; }
  const std::filesystem::path& destination() const { return dest_; }
  const std::vector<StepRecord>& steps() const { return steps_; }

  void beforeUpdate(const phonelm::nicopedia_muon_boundary::StepInput& input) override {
    if (!ready_) return;
    pending_.reset();
    if (input.preW == nullptr || input.preMomentum == nullptr || input.gradient == nullptr)
      return;
    const auto pre = layerNineMuon(*input.preW);
    const auto pm = layerNineMuon(*input.preMomentum);
    const auto g = layerNineMuon(*input.gradient);
    if (!validLayerNine(pre) || !validLayerNine(pm) || !validLayerNine(g)) return;
    auto pending = std::make_shared<StepRecord>();
    pending->step = input.step;
    pending->batchIds = input.batchIds;
    pending->loss = input.loss;
    pending->muonLearningRate = input.config.muonLearningRate;
    pending->auxiliaryAdamLearningRate = input.config.auxiliaryAdamLearningRate;
    pending->momentum = input.config.momentum;
    pending->nesterov = input.config.nesterov;
    pending->nsSteps = input.config.nsSteps;
    pending->optimizerStep = input.config.optimizerStep;
    pending->backend = input.backend ? input.backend : "";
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
  }

  void afterUpdate(const phonelm::nicopedia_muon_boundary::StepOutcome& outcome,
                   const phonelm::qnn::TinyTransformerParameters* postW,
                   const phonelm::qnn::TinyTransformerParameters* postMomentum) override {
    if (!ready_) return;
    if (!pending_) return;  // no pending after a failed/missing pre step
    StepRecord s = std::move(*pending_);
    pending_.reset();  // never leave pending after a step (success or failure)
    s.rpcStatus = outcome.rpcStatus;
    s.fallback = outcome.fallback;
    s.outputFinite = outcome.outputFinite;
    s.updateError = outcome.updateError;
    s.healthOk = outcome.healthOk;
    s.published = outcome.published;
    s.failed = !outcome.ok || !outcome.published || outcome.rpcStatus != 0 ||
               outcome.fallback || !outcome.outputFinite || outcome.updateError ||
               !outcome.healthOk || postW == nullptr || postMomentum == nullptr;
    // All-or-nothing post data: validate all six matrices before accepting any.
    if (!s.failed) {
      const auto post = layerNineMuon(*postW);
      const auto postM = layerNineMuon(*postMomentum);
      bool valid = validLayerNine(post) && validLayerNine(postM);
      if (valid) {
        for (std::size_t i = 0; i < post.size(); ++i) {
          if (post[i].suffix != s.matrices[i].suffix ||
              post[i].shape != s.matrices[i].shape ||
              post[i].fanOut != s.matrices[i].fanOut ||
              post[i].fanIn != s.matrices[i].fanIn ||
              post[i].values->size() != s.matrices[i].preW.size()) {
            valid = false;
            break;
          }
        }
      }
      if (valid) {
        for (std::size_t i = 0; i < post.size(); ++i) {
          s.matrices[i].postW = *post[i].values;
          s.matrices[i].postMomentum = *postM[i].values;
          s.matrices[i].hasPost = true;
        }
      } else {
        // Capture-side validation failure: record it separately and never
        // overwrite the actual publication status.
        s.captureFailed = true;
      }
    }
    steps_.push_back(std::move(s));
  }

  // Write the captured tensors + manifest to the fresh destination.  Returns
  // false (and leaves no output) if the destination already exists, is a
  // symlink, or any write fails.  All-or-nothing: a fresh staging directory is
  // reserved with an exclusive create_directory (a pre-existing staging path,
  // including a symlink, is refused and never removed); only the files this
  // call created are cleaned on failure, then the empty staging directory is
  // removed and the completed directory renamed into place.
  bool finalize() {
    if (!ready_ || steps_.empty()) return false;
    std::error_code ec;
    if (std::filesystem::exists(dest_, ec) || isSymlinkOrReparse(dest_)) return false;
    if (hasSymlinkComponent(dest_)) return false;
    const std::filesystem::path staging = dest_.parent_path() / (outputName_ + ".tmp");
    // Refuse a pre-existing staging path (file, directory or symlink); never
    // delete or reuse it.
    if (isSymlinkOrReparse(staging) || std::filesystem::exists(staging, ec)) return false;
    // Exclusive reservation: create_directory fails if the path appeared
    // between the check above and this call.
    if (!std::filesystem::create_directory(staging, ec) || ec) return false;
    std::vector<std::filesystem::path> owned;
    bool ok = true;
    try {
      for (auto& s : steps_) {
        s.records.clear();
        for (auto& m : s.matrices) {
          const std::array<std::pair<const char*, const std::vector<float>*>, 5> roles = {{
              {"pre_w", &m.preW}, {"pre_momentum", &m.preMomentum},
              {"gradient", &m.gradient}, {"post_w", &m.postW},
              {"post_momentum", &m.postMomentum}}};
          for (std::size_t r = 0; r < roles.size(); ++r) {
            const std::string role = roles[r].first;
            if ((role == "post_w" || role == "post_momentum") && !m.hasPost) continue;
            const std::string base = "step" + std::to_string(s.step) + "." + role + "." + m.suffix;
            const std::string file = base + ".f32";
            const std::filesystem::path target = staging / file;
            if (std::filesystem::exists(target, ec) || isSymlinkOrReparse(target)) { ok = false; break; }
            TensorRecord rec;
            rec.name = base;
            rec.file = file;
            rec.role = role;
            rec.suffix = m.suffix;
            rec.layer = std::uint32_t(kCaptureLayer);
            rec.shape = m.shape;
            rec.fanOut = m.fanOut;
            rec.fanIn = m.fanIn;
            rec.offset = 0;
            rec.bytes = roles[r].second->size() * sizeof(float);
            rec.sha256 = writeFloat32Le(target, *roles[r].second);
            owned.push_back(target);
            s.records.push_back(std::move(rec));
          }
          if (!ok) break;
        }
        if (!ok) break;
      }
      if (ok) {
        const std::filesystem::path manifest = staging / "manifest.json";
        if (std::filesystem::exists(manifest, ec) || isSymlinkOrReparse(manifest)) {
          ok = false;
        } else {
          writeManifest(staging);
          owned.push_back(manifest);
        }
      }
    } catch (...) {
      ok = false;
    }
    if (!ok) {
      cleanOwned(staging, owned);
      return false;
    }
    std::filesystem::rename(staging, dest_, ec);
    if (ec) {
      cleanOwned(staging, owned);
      return false;
    }
    ready_ = false;
    return true;
  }
 private:
  static bool isSymlinkOrReparse(const std::filesystem::path& path) {
#if defined(_WIN32)
    const DWORD attributes = ::GetFileAttributesW(path.c_str());
    if (attributes != INVALID_FILE_ATTRIBUTES &&
        (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return true;
#endif
    std::error_code ec;
    return std::filesystem::is_symlink(std::filesystem::symlink_status(path, ec)) && !ec;
  }

  static bool hasSymlinkComponent(const std::filesystem::path& path) {
    std::filesystem::path current;
    for (const auto& part : path) {
      current /= part;
      if (isSymlinkOrReparse(current)) return true;
    }
    return false;
  }

  // Remove only the files this finalize call created, then remove the now
  // empty staging directory.  Never recursively delete unrelated content.
  static void cleanOwned(const std::filesystem::path& staging,
                         const std::vector<std::filesystem::path>& owned) {
    std::error_code ec;
    for (const auto& path : owned) {
      if (isSymlinkOrReparse(path)) continue;
      std::filesystem::remove(path, ec);
    }
    std::filesystem::remove(staging, ec);  // non-recursive: only if empty
  }

  void writeManifest(const std::filesystem::path& dir) const {
    std::ofstream out(dir / "manifest.json", std::ios::trunc);
    if (!out) throw std::runtime_error("LOSS1B_MANIFEST_OPEN");
    out << "{\n";
    out << "  \"schema\": \"" << kSchema << "\",\n";
    out << "  \"flags\": {\"python_replay\": true, \"qnn_comparison\": false, \"numerical_terminal\": false, \"host_only\": true, \"qnn_evidence\": false, \"capture_adapter\": true, \"synthetic_only\": true},\n";
    out << "  \"capture_adapter\": {\"instance_only\": true, \"production_hook\": false, \"fixed_private_root\": \"" << kFixedPrivateRoot
        << "\", \"synthetic_marker\": \"" << kSyntheticMarker << "\", \"layer_zero_based\": " << kCaptureLayer << "},\n";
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
          << ", \"capture_failed\": " << (s.captureFailed ? "true" : "false") << ", \"post_state_recorded\": " << ((s.failed || s.captureFailed) ? "false" : "true") << "}"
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
    out.flush();
    const bool wrote = out.good();
    out.close();
    if (!wrote || out.fail()) throw std::runtime_error("LOSS1B_MANIFEST_WRITE");
  }

  bool ready_ = false;
  std::filesystem::path root_;
  std::filesystem::path dest_;
  std::string outputName_;
  std::shared_ptr<StepRecord> pending_;
  std::vector<StepRecord> steps_;
};

}  // namespace phonelm::nicopedia_muon_capture
