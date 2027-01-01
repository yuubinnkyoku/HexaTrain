// SPDX-License-Identifier: Apache-2.0
// loss-1c: dedicated headless Android debug/instrumentation-only fixed
// synthetic QNN HTP backward -> production HVX 8-worker Original Muon + Aux
// Adam capture.
//
// This is NOT ordinary training and has NO hook in the normal training path:
// only the dedicated headless driver constructs a Loss1cCapture instance and
// passes it explicitly to phonelm::nicopedia_muon_boundary::runStep.
//
// Honest schema: "loss1c.headless_capture.v1" with host_only=false and
// qnn_evidence=true.  It records, for zero-based layer 9, the six SSOT Muon
// matrices (pre_w, pre_momentum, gradient, post_w, post_momentum) for the two
// fixed synthetic steps, plus the QNN status / per-example finite checks /
// loss / gradient / updated-state finite checks / HVX rpc, fallback and
// worker-identity metadata / actual backend / hashes / provenance.  Bad
// capture data is never published: a capture-side failure is recorded as
// capture_failed without falsifying the step's publication status.
#pragma once

#include "nicopedia_muon_boundary.h"
#include "nicopedia_muon_capture_adapter.h"
#include "nicopedia_muon_optimizer.h"
#include "qnn/qnn_runtime.h"

#include <array>
#include <cmath>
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

namespace phonelm::loss1c {

inline constexpr const char* kSchema = "loss1c.headless_capture.v1";
inline constexpr const char* kMarker = "loss1c-headless-synthetic-x0-20270102";
inline constexpr const char* kHostFixedRoot = "build/private-data/loss1c";
inline constexpr std::uint32_t kCaptureLayer = 9;
// Approved canonical app-private dataDir anchors (exact, no trailing slash).
inline constexpr const char* kApprovedAnchorUser = "/data/user/0/com.yuubinnkyoku.phonelm";
inline constexpr const char* kApprovedAnchorData = "/data/data/com.yuubinnkyoku.phonelm";
inline constexpr const char* kFixedChild = "no_backup/loss1c";
// Sanitized per-check reason codes (never contain a path).
inline constexpr const char* kReasonOk = "OK";
inline constexpr const char* kReasonMarkerMismatch = "MARKER_MISMATCH";
inline constexpr const char* kReasonOutputNameInvalid = "OUTPUT_NAME_INVALID";
inline constexpr const char* kReasonUuidInvalid = "UUID_INVALID";
inline constexpr const char* kReasonTraversal = "TRAVERSAL";
inline constexpr const char* kReasonAnchorNotApproved = "ANCHOR_NOT_APPROVED";
inline constexpr const char* kReasonAnchorNotDirectory = "ANCHOR_NOT_DIRECTORY";
inline constexpr const char* kReasonHostRootMismatch = "HOST_ROOT_MISMATCH";
inline constexpr const char* kReasonHostRootAbsolute = "HOST_ROOT_ABSOLUTE";
inline constexpr const char* kReasonSymlinkNoBackup = "SYMLINK_NO_BACKUP";
inline constexpr const char* kReasonSymlinkRoot = "SYMLINK_ROOT";
inline constexpr const char* kReasonSymlinkDest = "SYMLINK_DEST";
inline constexpr const char* kReasonStaleDest = "STALE_DEST";
inline constexpr const char* kReasonDestNotUnderAnchor = "DEST_NOT_UNDER_ANCHOR";
inline constexpr const char* kReasonTestAliasMismatch = "TEST_ALIAS_MISMATCH";
inline constexpr const char* kReasonJniNullArg = "JNI_NULL_ARG";
inline constexpr const char* kReasonFsError = "FS_ERROR";

// QNN HTP status for one training step (prepare once, execute per example).
struct QnnStatus {
  bool prepared = false;
  bool executed = false;
  bool appReadValidated = false;
  bool inputFinite = true;
  bool targetFinite = true;
  bool parametersFinite = true;
  int exampleCount = 0;
  std::vector<bool> exampleLossFinite;
  std::vector<bool> exampleGradientFinite;
  std::vector<bool> exampleOutputFinite;
  bool batchLossFinite = true;
  bool batchGradientFinite = true;
  bool updatedStateFinite = true;
  std::string backend;
};

// HVX 8-worker optimizer status for one step.
struct HvxStatus {
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  int kernelStatus = 0;
  int workerCount = 0;
  int workerCountDim = 0;
  int nsSteps = 0;
  bool workerIdentityOk = false;
  bool ok = false;
};

struct Loss1cStep {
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
  // Boundary / publication status (truthful).
  bool ok = false;
  bool published = false;
  bool failed = false;
  bool captureFailed = false;
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  bool updateError = false;
  bool healthOk = true;
  bool candidateValid = true;
  QnnStatus qnn;
  HvxStatus hvx;
  struct Matrix {
    std::string suffix;
    std::vector<std::uint32_t> shape;
    std::uint32_t fanOut = 0;
    std::uint32_t fanIn = 0;
    std::vector<float> preW, preMomentum, gradient, postW, postMomentum;
    bool hasPost = false;
  };
  std::vector<Matrix> matrices;
  std::vector<phonelm::nicopedia_muon_capture::TensorRecord> records;
};

// Pure lexical decision for the capture path (no filesystem access).  Device
// mode: `anchorOrRoot` is the trusted app-private dataDir anchor (exactly one
// of the approved package roots), the child is the fixed no_backup/loss1c and
// `outputName` must be a valid run-<uuid>.  Host mode: `anchorOrRoot` must be
// the fixed relative host root and `outputName` a safe single component.
// Returns one of the sanitized kReason* codes (never a path).
inline const char* classifyCapturePath(const std::string& anchorOrRoot,
                                       const std::string& outputName,
                                       const std::string& marker,
                                       bool deviceMode) {
  if (marker != kMarker) return kReasonMarkerMismatch;
  if (anchorOrRoot.empty()) return deviceMode ? kReasonAnchorNotApproved : kReasonHostRootMismatch;
  if (anchorOrRoot.find("..") != std::string::npos) return kReasonTraversal;
  if (outputName.find("..") != std::string::npos || outputName.find('/') != std::string::npos ||
      outputName.find('\\') != std::string::npos)
    return kReasonTraversal;
  if (outputName.empty() || outputName == ".") return kReasonOutputNameInvalid;
  if (deviceMode) {
    const bool approvedAnchor =
        anchorOrRoot == kApprovedAnchorUser || anchorOrRoot == kApprovedAnchorData;
    if (!approvedAnchor) return kReasonAnchorNotApproved;
    // run-<8>-<4>-<4>-<4>-<12> lowercase hex uuid.
    if (outputName.size() != 40 || outputName.rfind("run-", 0) != 0)
      return kReasonUuidInvalid;
    for (std::size_t i = 4; i < outputName.size(); ++i) {
      const char c = outputName[i];
      if (i == 12 || i == 17 || i == 22 || i == 27) {
        if (c != '-') return kReasonUuidInvalid;
      } else if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
        return kReasonUuidInvalid;
      }
    }
  } else {
    if (anchorOrRoot.find(':') != std::string::npos || anchorOrRoot.rfind("/", 0) == 0 ||
        anchorOrRoot.rfind("\\", 0) == 0)
      return kReasonHostRootAbsolute;
    const std::filesystem::path rootPath = std::filesystem::path(anchorOrRoot).lexically_normal();
    if (rootPath != std::filesystem::path(kHostFixedRoot)) return kReasonHostRootMismatch;
    for (const char c : outputName) {
      const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
      if (!safe) return kReasonOutputNameInvalid;
    }
  }
  return kReasonOk;
}

// Shared below-trusted-anchor device filesystem check (used at init and at
// publication).  Only the components BELOW the trusted anchor are inspected
// (no_backup, no_backup/loss1c, the leaf destination and, when publication
// runs, the staging path); platform aliases above the anchor are allowed.
// Unexpected filesystem errors are rejected (never treated as absent); ENOENT
// is allowed only where absence is legitimate: no_backup may be absent before
// first launch, the root may be absent at init, the destination and staging
// must be absent.  `reason` receives a sanitized code (never a path).
inline bool deviceBelowAnchorValid(const std::filesystem::path& anchor,
                                   const std::filesystem::path& root,
                                   const std::filesystem::path& dest,
                                   const std::filesystem::path& staging,
                                   std::string* reason = nullptr) {
  auto fail = [&](const char* code) {
    if (reason) *reason = code;
    return false;
  };

  auto linkOrReparse = [](const std::filesystem::path& path, bool* isLink,
                          bool* isDir, bool* exists, std::error_code* ecOut) {
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::symlink_status(path, ec);
    *ecOut = ec;
    *exists = false;
    *isLink = false;
    *isDir = false;
    if (ec && ec != std::errc::no_such_file_or_directory) return false;
    if (!ec && st.type() == std::filesystem::file_type::not_found) { *exists = false; return true; }
    if (ec) { *exists = false; return true; }
    *exists = true;
#if defined(_WIN32)
    const DWORD attrs = ::GetFileAttributesW(path.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
      *isLink = true;
#endif
    if (std::filesystem::is_symlink(st)) *isLink = true;
    *isDir = std::filesystem::is_directory(st);
    return true;
  };
  // anchor itself must be a directory
  {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(anchor, ec);
    if (ec || st.type() == std::filesystem::file_type::not_found) return fail(kReasonAnchorNotDirectory);
    if (!std::filesystem::is_directory(st)) return fail(kReasonAnchorNotDirectory);
  }
  const std::filesystem::path noBackup = anchor / "no_backup";
  bool exists = false, isLink = false, isDir = false;
  std::error_code ec;
  if (!linkOrReparse(noBackup, &isLink, &isDir, &exists, &ec)) return fail(kReasonFsError);
  if (exists) {
    if (isLink) return fail(kReasonSymlinkNoBackup);
    if (!isDir) return fail(kReasonSymlinkNoBackup);
  }
  // root = anchor/no_backup/loss1c
  if (!linkOrReparse(root, &isLink, &isDir, &exists, &ec)) return fail(kReasonFsError);
  if (exists) {
    if (isLink) return fail(kReasonSymlinkRoot);
    if (!isDir) return fail(kReasonSymlinkRoot);
  }
  // leaf destination: must not exist, and must not be a symlink even if dangling
  if (!linkOrReparse(dest, &isLink, &isDir, &exists, &ec)) return fail(kReasonFsError);
  if (exists) {
    if (isLink) return fail(kReasonSymlinkDest);
    return fail(kReasonStaleDest);
  }
  if (!staging.empty()) {
    if (!linkOrReparse(staging, &isLink, &isDir, &exists, &ec)) return fail(kReasonFsError);
    if (exists) {
      if (isLink) return fail(kReasonSymlinkDest);
      return fail(kReasonStaleDest);
    }
  }
  return true;
}

class Loss1cCapture final : public phonelm::nicopedia_muon_boundary::Observer {
 public:
  // Device mode (true): `anchorOrRoot` must be exactly an approved app-private
  // dataDir anchor; the capture root is the fixed child no_backup/loss1c under
  // that anchor.  Symlinks are rejected for the components BELOW the anchor
  // (no_backup, the root, the destination) and traversal is rejected; symlink
  // components above the anchor (e.g. a platform /data/user/0 alias) are not
  // inspected.  Host mode (false): `anchorOrRoot` must be the fixed relative
  // host root.  `reason` receives a sanitized reason code (never a path).
  bool initialize(const std::string& anchorOrRoot, const std::string& outputName,
                  const std::string& marker, bool deviceMode,
                  std::string* reason = nullptr) {
    auto fail = [&](const char* code) {
      if (reason) *reason = code;
      return false;
    };
    std::string localReason;
    const char* lexical = classifyCapturePath(anchorOrRoot, outputName, marker, deviceMode);
    if (std::string(lexical) != kReasonOk) return fail(lexical);
    std::filesystem::path rootPath;
    if (deviceMode) {
      const std::filesystem::path anchorPath(anchorOrRoot);
      rootPath = anchorPath / kFixedChild;
      const std::filesystem::path dest = rootPath / outputName;
      // Defensive: the destination must stay under the canonical fixed root.
      const std::string rootText = rootPath.lexically_normal().generic_string();
      const std::string destText = dest.lexically_normal().generic_string();
      if (destText.rfind(rootText + "/", 0) != 0) return fail(kReasonDestNotUnderAnchor);
      // Shared below-trusted-anchor device check (init): only no_backup, root
      // and leaf are inspected; platform aliases above the anchor are allowed.
      if (!deviceBelowAnchorValid(anchorPath, rootPath, dest, std::filesystem::path(), &localReason))
        return fail(localReason.empty() ? kReasonFsError : localReason.c_str());
      anchor_ = anchorPath;
      deviceMode_ = true;
      root_ = rootPath;
      dest_ = dest;
      outputName_ = outputName;
    } else {
      rootPath = std::filesystem::path(anchorOrRoot).lexically_normal();
      if (hasSymlinkComponent(rootPath)) return fail(kReasonSymlinkRoot);
      const std::filesystem::path dest = rootPath / outputName;
      if (isSymlinkOrReparse(dest) || hasSymlinkComponent(dest)) return fail(kReasonSymlinkDest);
      std::error_code ec;
      if (std::filesystem::exists(dest, ec)) return fail(kReasonStaleDest);
      deviceMode_ = false;
      anchor_.clear();
      root_ = rootPath;
      dest_ = dest;
      outputName_ = outputName;
    }
    ready_ = true;
    steps_.clear();
    pending_.reset();
    if (reason) *reason = kReasonOk;
    return true;
  }

  bool ready() const { return ready_; }
  const std::filesystem::path& destination() const { return dest_; }
  const std::vector<Loss1cStep>& steps() const { return steps_; }

  void beforeUpdate(const phonelm::nicopedia_muon_boundary::StepInput& input) override {
    if (!ready_) return;
    pending_.reset();
    if (input.preW == nullptr || input.preMomentum == nullptr || input.gradient == nullptr) return;
    const auto pre = phonelm::nicopedia_muon_capture::layerNineMuon(*input.preW);
    const auto pm = phonelm::nicopedia_muon_capture::layerNineMuon(*input.preMomentum);
    const auto g = phonelm::nicopedia_muon_capture::layerNineMuon(*input.gradient);
    if (!phonelm::nicopedia_muon_capture::validLayerNine(pre) ||
        !phonelm::nicopedia_muon_capture::validLayerNine(pm) ||
        !phonelm::nicopedia_muon_capture::validLayerNine(g)) return;
    auto pending = std::make_shared<Loss1cStep>();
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
      Loss1cStep::Matrix m;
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
    if (!pending_) return;
    Loss1cStep s = std::move(*pending_);
    pending_.reset();
    s.rpcStatus = outcome.rpcStatus;
    s.fallback = outcome.fallback;
    s.outputFinite = outcome.outputFinite;
    s.updateError = outcome.updateError;
    s.healthOk = outcome.healthOk;
    s.candidateValid = outcome.candidateValid;
    s.ok = outcome.ok;
    s.published = outcome.published;
    s.failed = !outcome.ok || !outcome.published;
    if (!s.failed && postW != nullptr && postMomentum != nullptr) {
      const auto post = phonelm::nicopedia_muon_capture::layerNineMuon(*postW);
      const auto postM = phonelm::nicopedia_muon_capture::layerNineMuon(*postMomentum);
      bool valid = phonelm::nicopedia_muon_capture::validLayerNine(post) &&
                   phonelm::nicopedia_muon_capture::validLayerNine(postM);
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
        s.captureFailed = true;  // never falsify publication status
      }
    } else if (!s.failed) {
      s.captureFailed = true;
    }
    steps_.push_back(std::move(s));
  }

  // Attach the QNN/HVX status recorded by the headless driver for a step
  // (before finalize).  Index is zero-based into steps().
  void setStepStatus(std::size_t index, const QnnStatus& qnn, const HvxStatus& hvx) {
    if (index < steps_.size()) {
      steps_[index].qnn = qnn;
      steps_[index].hvx = hvx;
    }
  }

  // Evidence provenance: only the device QNN/HVX driver may claim
  // qnn_evidence=true.  Host fake tests use kHostFake and never claim QNN
  // evidence or an actual comparison.
  enum class EvidenceMode { kHostFake, kDeviceQnn };

  // A step is valid only when it was actually published and its capture data
  // is complete and consistent, with genuine QNN/HVX status for the device.
  static bool stepValid(const Loss1cStep& s, EvidenceMode mode) {
    if (!s.ok || !s.published || s.failed || s.captureFailed) return false;
    if (s.matrices.size() != 6) return false;
    for (const auto& m : s.matrices) if (!m.hasPost) return false;
    if (!s.qnn.prepared || !s.qnn.executed || !s.qnn.appReadValidated) return false;
    if (!s.qnn.inputFinite || !s.qnn.targetFinite || !s.qnn.parametersFinite) return false;
    if (!s.qnn.batchLossFinite || !s.qnn.batchGradientFinite || !s.qnn.updatedStateFinite) return false;
    if (s.qnn.exampleCount != 8 || s.qnn.exampleLossFinite.size() != 8 ||
        s.qnn.exampleGradientFinite.size() != 8 || s.qnn.exampleOutputFinite.size() != 8)
      return false;
    for (int i = 0; i < 8; ++i)
      if (!s.qnn.exampleLossFinite[i] || !s.qnn.exampleGradientFinite[i] ||
          !s.qnn.exampleOutputFinite[i]) return false;
    if (s.hvx.rpcStatus != 0 || s.hvx.fallback || !s.hvx.outputFinite || !s.hvx.ok) return false;
    if (!s.hvx.workerIdentityOk || s.hvx.workerCount != 8 || s.hvx.workerCountDim != 8 ||
        s.hvx.kernelStatus != 0 || s.hvx.nsSteps != 5) return false;
    if (mode == EvidenceMode::kDeviceQnn && s.qnn.backend.empty()) return false;
    return true;
  }

  // Write tensors + honest manifest (schema loss1c.headless_capture.v1) to the
  // fresh destination.  Enforces exactly 2 valid steps and exactly 60 tensors
  // (all six matrices with pre+post roles); any invalid/failed step refuses
  // publication and leaves no output.  Safe staging: pre-existing staging is
  // refused, the staging dir is reserved exclusively, only owned files are
  // cleaned.
  bool finalize(const std::string& provenanceNote = "", EvidenceMode mode = EvidenceMode::kHostFake) {
    if (!ready_ || steps_.size() != 2) return false;
    std::size_t totalTensors = 0;
    for (const auto& s : steps_) {
      if (!stepValid(s, mode)) return false;
      totalTensors += s.matrices.size() * 5;
    }
    if (totalTensors != 60) return false;
    std::error_code ec;
    const std::filesystem::path staging = dest_.parent_path() / (outputName_ + ".tmp");
    if (deviceMode_) {
      // Shared below-trusted-anchor device check at publication (commit):
      // recheck no_backup / root / leaf / staging; unexpected fs errors reject.
      std::string reason;
      if (!deviceBelowAnchorValid(anchor_, root_, dest_, staging, &reason)) return false;
    } else {
      if (isSymlinkOrReparse(root_)) return false;
      if (std::filesystem::exists(dest_, ec) || isSymlinkOrReparse(dest_)) return false;
      if (hasSymlinkComponent(dest_)) return false;
      if (isSymlinkOrReparse(staging) || std::filesystem::exists(staging, ec)) return false;
    }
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
            phonelm::nicopedia_muon_capture::TensorRecord rec;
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
            rec.sha256 = phonelm::nicopedia_muon_capture::writeFloat32Le(target, *roles[r].second);
            owned.push_back(target);
            s.records.push_back(std::move(rec));
          }
          if (!ok) break;
        }
        if (!ok) break;
      }
      if (ok) {
        const std::filesystem::path manifest = staging / "manifest.json";
        if (std::filesystem::exists(manifest, ec) || isSymlinkOrReparse(manifest)) ok = false;
        else {
          writeManifest(staging, provenanceNote, mode);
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
  static void cleanOwned(const std::filesystem::path& staging,
                         const std::vector<std::filesystem::path>& owned) {
    std::error_code ec;
    for (const auto& path : owned) {
      if (isSymlinkOrReparse(path)) continue;
      std::filesystem::remove(path, ec);
    }
    std::filesystem::remove(staging, ec);
  }

  void writeManifest(const std::filesystem::path& dir, const std::string& provenanceNote, EvidenceMode mode) const {
    std::ofstream out(dir / "manifest.json", std::ios::trunc);
    if (!out) throw std::runtime_error("LOSS1C_MANIFEST_OPEN");
    out << "{\n";
    out << "  \"schema\": \"" << kSchema << "\",\n";
    const bool device = mode == EvidenceMode::kDeviceQnn;
    out << "  \"flags\": {\"host_only\": " << (device ? "false" : "true")
        << ", \"qnn_evidence\": " << (device ? "true" : "false")
        << ", \"qnn_comparison\": " << (device ? "true" : "false")
        << ", \"numerical_terminal\": false, \"synthetic_only\": true, \"capture_adapter\": true, \"python_replay\": true},\n";
    out << "  \"capture_adapter\": {\"instance_only\": true, \"production_hook\": false, \"synthetic_marker\": \"" << kMarker << "\", \"layer_zero_based\": " << kCaptureLayer << "},\n";
    out << "  \"provenance\": {\"model\": \"headwise_g1_sigmoid\", \"seed\": 1, \"initializer\": \"tiny_lm::initialParameters\", \"stream\": \"LCG x0=20270102 x=(1664525x+1013904223) mod 2^32 token=x>>22\", \"batches\": 2, \"batch_size\": 8, \"tokens\": 32, \"effective_lr\": {\"muon\": 0.005, \"aux_adam\": 0.0022}, \"momentum\": 0.95, \"nesterov\": true, \"ns_steps\": 5, \"note\": \"" << provenanceNote << "\"},\n";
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
          << ", \"status\": {\"ok\": " << (s.ok ? "true" : "false")
          << ", \"published\": " << (s.published ? "true" : "false")
          << ", \"failed\": " << (s.failed ? "true" : "false")
          << ", \"capture_failed\": " << (s.captureFailed ? "true" : "false")
          << ", \"rpc_status\": " << s.rpcStatus
          << ", \"fallback\": " << (s.fallback ? "true" : "false")
          << ", \"output_finite\": " << (s.outputFinite ? "true" : "false")
          << ", \"update_error\": " << (s.updateError ? "true" : "false")
          << ", \"health_ok\": " << (s.healthOk ? "true" : "false")
          << ", \"candidate_valid\": " << (s.candidateValid ? "true" : "false")
          << ", \"post_state_recorded\": " << ((s.failed || s.captureFailed) ? "false" : "true") << "}"
          << ", \"qnn\": {\"prepared\": " << (s.qnn.prepared ? "true" : "false")
          << ", \"executed\": " << (s.qnn.executed ? "true" : "false")
          << ", \"app_read_validated\": " << (s.qnn.appReadValidated ? "true" : "false")
          << ", \"input_finite\": " << (s.qnn.inputFinite ? "true" : "false")
          << ", \"target_finite\": " << (s.qnn.targetFinite ? "true" : "false")
          << ", \"parameters_finite\": " << (s.qnn.parametersFinite ? "true" : "false")
          << ", \"example_count\": " << s.qnn.exampleCount
          << ", \"example_loss_finite\": [";
      for (std::size_t i = 0; i < s.qnn.exampleLossFinite.size(); ++i) out << (i ? ", " : "") << (s.qnn.exampleLossFinite[i] ? "true" : "false");
      out << "], \"example_gradient_finite\": [";
      for (std::size_t i = 0; i < s.qnn.exampleGradientFinite.size(); ++i) out << (i ? ", " : "") << (s.qnn.exampleGradientFinite[i] ? "true" : "false");
      out << "], \"example_output_finite\": [";
      for (std::size_t i = 0; i < s.qnn.exampleOutputFinite.size(); ++i) out << (i ? ", " : "") << (s.qnn.exampleOutputFinite[i] ? "true" : "false");
      out << "], \"batch_loss_finite\": " << (s.qnn.batchLossFinite ? "true" : "false")
          << ", \"batch_gradient_finite\": " << (s.qnn.batchGradientFinite ? "true" : "false")
          << ", \"updated_state_finite\": " << (s.qnn.updatedStateFinite ? "true" : "false")
          << ", \"backend\": \"" << s.qnn.backend << "\"}"
          << ", \"hvx\": {\"rpc_status\": " << s.hvx.rpcStatus
          << ", \"fallback\": " << (s.hvx.fallback ? "true" : "false")
          << ", \"output_finite\": " << (s.hvx.outputFinite ? "true" : "false")
          << ", \"kernel_status\": " << s.hvx.kernelStatus
          << ", \"worker_count\": " << s.hvx.workerCount
          << ", \"worker_count_dim\": " << s.hvx.workerCountDim
          << ", \"ns_steps\": " << s.hvx.nsSteps
          << ", \"worker_identity_ok\": " << (s.hvx.workerIdentityOk ? "true" : "false")
          << ", \"ok\": " << (s.hvx.ok ? "true" : "false") << "}"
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
    if (!wrote || out.fail()) throw std::runtime_error("LOSS1C_MANIFEST_WRITE");
  }

  bool ready_ = false;
  bool deviceMode_ = false;
  std::filesystem::path anchor_;
  std::filesystem::path root_;
  std::filesystem::path dest_;
  std::string outputName_;
  std::shared_ptr<Loss1cStep> pending_;
  std::vector<Loss1cStep> steps_;
};

}  // namespace phonelm::loss1c
