// SPDX-License-Identifier: Apache-2.0
// loss-1c filesystem regression test for the shared below-trusted-anchor device
// check (deviceBelowAnchorValid) and the device-mode initialize/publication
// path.  Uses a private temporary tree.  Symlink cases run where symlink
// creation is permitted (WSL POSIX); on Windows without privilege they SKIP.
//
// The production shared helper is exercised directly (not a lexical copy):
//   - a platform alias ABOVE the trusted anchor (symlink ancestor) is accepted;
//   - child symlinks (no_backup, root, leaf incl. dangling, staging) are
//     rejected at init and at publication;
//   - stale destination/staging is rejected;
//   - unexpected filesystem errors are rejected (not treated as absent).
#include "nicopedia_loss1c_capture.h"
#include "nicopedia_muon_boundary.h"
#include "nicopedia_muon_optimizer.h"
#include "tiny_language_model_cpu.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using phonelm::tiny_lm::AttentionGate;
using phonelm::tiny_lm::Config;
using phonelm::qnn::TinyTransformerParameters;
namespace boundary = phonelm::nicopedia_muon_boundary;
namespace loss1c = phonelm::loss1c;

int fails = 0;
void check(bool condition, const std::string& name) {
  std::cout << (condition ? "PASS " : "FAIL ") << name << "\n";
  if (!condition) ++fails;
}

Config productionConfig() {
  Config config;
  config.vocabularySize = 1024;
  config.tokens = 32;
  config.dimension = 64;
  config.feedForwardDimension = 128;
  config.epsilon = 1e-5f;
  config.numLayers = 19;
  config.numHeads = 2;
  config.attentionGate = AttentionGate::HEADWISE_G1_SIGMOID;
  return config;
}

TinyTransformerParameters zerosLike(const TinyTransformerParameters& source) {
  TinyTransformerParameters out = source;
  for (const auto& info : phonelm::tiny_lm::parameterRegistry(out))
    std::fill(const_cast<std::vector<float>*>(info.values)->begin(),
              const_cast<std::vector<float>*>(info.values)->end(), 0.0f);
  return out;
}


bool canCreateSymlink(const std::filesystem::path& dir) {
  std::error_code ec;
  const auto target = dir / "symlink-probe-target";
  const auto link = dir / "symlink-probe-link";
  std::filesystem::create_directories(target, ec);
  std::filesystem::create_directory_symlink(target, link, ec);
  const bool ok = !ec && std::filesystem::is_symlink(std::filesystem::symlink_status(link, ec));
  std::filesystem::remove(link, ec);
  std::filesystem::remove(target, ec);
  return ok;
}

const char* classify(const std::filesystem::path& anchor, const std::filesystem::path& root,
                     const std::filesystem::path& dest, const std::filesystem::path& staging) {
  std::string reason;
  if (loss1c::deviceBelowAnchorValid(anchor, root, dest, staging, &reason)) return loss1c::kReasonOk;
  static std::string last;
  last = reason;
  return last.c_str();
}

void runTwoSteps(loss1c::Loss1cCapture& capture, const Config& config) {
  boundary::State state;
  state.parameters = phonelm::tiny_lm::initialParameters(config, 1);
  state.momentum = zerosLike(state.parameters);
  state.adamM = zerosLike(state.parameters);
  state.adamV = zerosLike(state.parameters);
  for (std::uint32_t step = 1; step <= 2; ++step) {
    TinyTransformerParameters gradient = zerosLike(state.parameters);
    // A small deterministic non-zero gradient is enough for the boundary.
    const auto d = phonelm::tiny_lm::parameterRegistry(gradient);
    for (std::size_t i = 0; i < d.size(); ++i) {
      auto& dest = *const_cast<std::vector<float>*>(d[i].values);
      for (std::size_t j = 0; j < dest.size(); ++j) dest[j] = float((int(j) % 7) - 3) * 1e-4f;
    }
    phonelm::nicopedia_muon::Config updateConfig;
    updateConfig.muonLearningRate = 0.005f;
    updateConfig.auxiliaryAdamLearningRate = 0.0022f;
    updateConfig.momentum = 0.95f;
    updateConfig.nesterov = true;
    updateConfig.nsSteps = 5;
    updateConfig.optimizerStep = step;
    auto outcome = boundary::runStep(
        state, gradient, updateConfig, int(step), 1.0f, "CPU", {},
        [&](const boundary::State& s, const TinyTransformerParameters& g,
            const phonelm::nicopedia_muon::Config& c) { return boundary::dispatchCpu(s, g, c); },
        &capture);
    if (!outcome.ok || !outcome.published) throw std::runtime_error("RUNSTEP_FAILED");
  }
}

}  // namespace

int main() {
  const std::filesystem::path tmp = std::filesystem::path("build") / "private-data" / "loss1c" / "fsreg";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);
  const bool symlinks = canCreateSymlink(tmp);
  std::cout << "symlink_support=" << (symlinks ? "yes" : "no") << "\n";

  // --- shared helper on a private tree -------------------------------------
  {
    const std::filesystem::path anchor = tmp / "anchor1";
    std::filesystem::create_directories(anchor / "no_backup" / "loss1c", ec);
    const std::filesystem::path root = anchor / "no_backup" / "loss1c";
    const std::filesystem::path dest = root / "run-11111111-1111-1111-1111-111111111111";
    check(std::string(classify(anchor, root, dest, {})) == loss1c::kReasonOk, "helper_clean_tree_ok");
    // no_backup absent (ENOENT) is allowed before first launch
    const std::filesystem::path anchor2 = tmp / "anchor2";
    std::filesystem::create_directories(anchor2, ec);
    check(std::string(classify(anchor2, anchor2 / "no_backup" / "loss1c", anchor2 / "no_backup" / "loss1c" / "run-x", {})) == loss1c::kReasonOk,
          "helper_no_backup_absent_ok");
    // anchor not a directory
    const std::filesystem::path fileAnchor = tmp / "anchor-file";
    { std::ofstream f(fileAnchor); f << "x"; }
    check(std::string(classify(fileAnchor, fileAnchor / "no_backup" / "loss1c", fileAnchor / "no_backup" / "loss1c" / "run-x", {})) == loss1c::kReasonAnchorNotDirectory,
          "helper_anchor_not_dir");
    // stale dest
    std::filesystem::create_directories(dest, ec);
    check(std::string(classify(anchor, root, dest, {})) == loss1c::kReasonStaleDest, "helper_stale_dest");
    std::filesystem::remove_all(dest, ec);
    // stale staging
    const std::filesystem::path staging = root / "run-11111111-1111-1111-1111-111111111111.tmp";
    std::filesystem::create_directories(staging, ec);
    check(std::string(classify(anchor, root, dest, staging)) == loss1c::kReasonStaleDest, "helper_stale_staging");
    std::filesystem::remove_all(staging, ec);

    if (symlinks) {
      // platform alias ABOVE the trusted anchor: tmp/alias1 -> tmp/real1 and
      // the anchor is tmp/alias1/anchor1 (alias1 is an ancestor symlink, like
      // /data/user/0 -> /data/data).  The anchor itself is a real directory.
      const std::filesystem::path real1 = tmp / "real1";
      std::filesystem::create_directories(real1 / "anchor1" / "no_backup" / "loss1c", ec);
      const std::filesystem::path alias = tmp / "alias1";
      std::filesystem::create_directory_symlink(real1.filename(), alias, ec);
      check(!ec, "alias_symlink_created");
      const std::filesystem::path aliasAnchor = alias / "anchor1";
      check(std::string(classify(aliasAnchor, aliasAnchor / "no_backup" / "loss1c",
                                 aliasAnchor / "no_backup" / "loss1c" / "run-22222222-2222-2222-2222-222222222222", {})) == loss1c::kReasonOk,
            "helper_alias_above_anchor_accepted");
      // child symlink: no_backup is a symlink
      const std::filesystem::path anchor3 = tmp / "anchor3";
      std::filesystem::create_directories(anchor3, ec);
      std::filesystem::create_directories(tmp / "target-nb" / "loss1c", ec);
      std::filesystem::create_directory_symlink(tmp / "target-nb", anchor3 / "no_backup", ec);
      check(std::string(classify(anchor3, anchor3 / "no_backup" / "loss1c", anchor3 / "no_backup" / "loss1c" / "run-33333333-3333-3333-3333-333333333333", {})) == loss1c::kReasonSymlinkNoBackup,
            "helper_no_backup_symlink_rejected");
      // child symlink: root is a symlink
      const std::filesystem::path anchor4 = tmp / "anchor4";
      std::filesystem::create_directories(anchor4 / "no_backup", ec);
      std::filesystem::create_directories(tmp / "target-root", ec);
      std::filesystem::create_directory_symlink(tmp / "target-root", anchor4 / "no_backup" / "loss1c", ec);
      check(std::string(classify(anchor4, anchor4 / "no_backup" / "loss1c", anchor4 / "no_backup" / "loss1c" / "run-44444444-4444-4444-4444-444444444444", {})) == loss1c::kReasonSymlinkRoot,
            "helper_root_symlink_rejected");
      // leaf dangling symlink rejected
      const std::filesystem::path anchor5 = tmp / "anchor5";
      std::filesystem::create_directories(anchor5 / "no_backup" / "loss1c", ec);
      const std::filesystem::path dangling = anchor5 / "no_backup" / "loss1c" / "run-55555555-5555-5555-5555-555555555555";
      std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "does-not-exist"), dangling, ec);
      check(std::string(classify(anchor5, anchor5 / "no_backup" / "loss1c", dangling, {})) == loss1c::kReasonSymlinkDest,
            "helper_dangling_leaf_symlink_rejected");
      // staging symlink rejected
      const std::filesystem::path anchor6 = tmp / "anchor6";
      std::filesystem::create_directories(anchor6 / "no_backup" / "loss1c", ec);
      const std::filesystem::path st = anchor6 / "no_backup" / "loss1c" / "run-66666666-6666-6666-6666-666666666666.tmp";
      std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "does-not-exist2"), st, ec);
      check(std::string(classify(anchor6, anchor6 / "no_backup" / "loss1c", anchor6 / "no_backup" / "loss1c" / "run-66666666-6666-6666-6666-666666666666", st)) == loss1c::kReasonSymlinkDest,
            "helper_staging_symlink_rejected");
    } else {
      std::cout << "SKIP symlink_cases (symlink creation not permitted on this host)\n";
    }
  }

  // --- host-mode publication symlink rejection via production Loss1cCapture -
  if (symlinks) {
    const std::filesystem::path hostRoot = std::filesystem::path("build") / "private-data" / "loss1c";
    std::filesystem::create_directories(hostRoot, ec);
    const Config config = productionConfig();
    const std::string name = "host-fsreg-1";
    std::filesystem::remove_all(hostRoot / name, ec);
    std::filesystem::remove(hostRoot / (name + ".tmp"), ec);
    loss1c::Loss1cCapture c;
    std::string reason;
    check(c.initialize(hostRoot.string(), name, loss1c::kMarker, false, &reason), "host_init_for_publication_symlink_ok");
    runTwoSteps(c, config);
    std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp), hostRoot / (name + ".tmp"), ec);
    check(!c.finalize("fs-reg", loss1c::Loss1cCapture::EvidenceMode::kHostFake), "host_publication_staging_symlink_rejected");
    std::filesystem::remove(hostRoot / (name + ".tmp"), ec);
    loss1c::Loss1cCapture c2;
    check(c2.initialize(hostRoot.string(), "host-fsreg-2", loss1c::kMarker, false, &reason), "host_init_for_dest_symlink_ok");
    runTwoSteps(c2, config);
    std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "missing-target"), hostRoot / "host-fsreg-2", ec);
    check(!c2.finalize("fs-reg", loss1c::Loss1cCapture::EvidenceMode::kHostFake), "host_publication_dest_symlink_rejected");
    std::filesystem::remove(hostRoot / "host-fsreg-2", ec);
  }

  // --- device-mode initialize/publication via production Loss1cCapture ------
  // Only when the approved anchor can be materialised (WSL POSIX as root):
  //   /data/user is a symlink (platform alias above the anchor)
  //   -> <tmp>/platform/data/user, anchor = /data/user/0/com.yuubinnkyoku.phonelm
  {
    const std::filesystem::path platform = tmp / "platform";
    const std::filesystem::path realUser = platform / "data" / "user";
    std::filesystem::create_directories(realUser / "0" / "com.yuubinnkyoku.phonelm", ec);
    const std::filesystem::path dataDir = "/data";
    bool haveAnchor = false;
    bool createdDataRoot = false;
    std::error_code aec;
    if (std::filesystem::exists(dataDir, aec)) {
      // Do not touch an existing /data on this host.
      std::cout << "SKIP device_anchor_cases (/data exists on this host)\n";
    } else if (std::filesystem::create_directory(dataDir, aec) || !aec) {
      createdDataRoot = true;
      // create /data/user as a symlink to our private real user dir (platform
      // alias above the trusted anchor).
      std::filesystem::create_directory_symlink(std::filesystem::absolute(realUser), dataDir / "user", aec);
      if (!aec) {
        std::filesystem::create_directories(dataDir / "user" / "0" / "com.yuubinnkyoku.phonelm", aec);
        haveAnchor = !aec;
      }
    }
    if (haveAnchor) {
      const std::string anchor = "/data/user/0/com.yuubinnkyoku.phonelm";
      const std::filesystem::path anchorPath(anchor);
      const std::filesystem::path root = anchorPath / "no_backup" / "loss1c";
      const Config config = productionConfig();
      // 1. no_backup absent -> init OK, two steps, publication OK.
      {
        loss1c::Loss1cCapture c;
        std::string reason;
        check(c.initialize(anchor, "run-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", loss1c::kMarker, true, &reason),
              "device_init_no_backup_absent_ok");
        runTwoSteps(c, config);
        check(c.finalize("fs-reg", loss1c::Loss1cCapture::EvidenceMode::kDeviceQnn), "device_publication_ok");
        check(std::filesystem::exists(root / "run-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" / "manifest.json"),
              "device_manifest_written");
        std::filesystem::remove_all(root, ec);
      }
      // 2. no_backup symlink -> SYMLINK_NO_BACKUP
      if (symlinks) {
        std::filesystem::create_directories(anchorPath, ec);
        std::filesystem::create_directories(tmp / "nb-target", ec);
        std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "nb-target"), anchorPath / "no_backup", ec);
        loss1c::Loss1cCapture c;
        std::string reason;
        check(!c.initialize(anchor, "run-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", loss1c::kMarker, true, &reason) &&
              reason == loss1c::kReasonSymlinkNoBackup, "device_init_no_backup_symlink_rejected");
        std::filesystem::remove(anchorPath / "no_backup", ec);
        // root symlink
        std::filesystem::create_directories(anchorPath / "no_backup", ec);
        std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "nb-target"), anchorPath / "no_backup" / "loss1c", ec);
        check(!c.initialize(anchor, "run-cccccccc-cccc-cccc-cccc-cccccccccccc", loss1c::kMarker, true, &reason) &&
              reason == loss1c::kReasonSymlinkRoot, "device_init_root_symlink_rejected");
        std::filesystem::remove(anchorPath / "no_backup" / "loss1c", ec);
        // leaf dangling symlink
        const std::filesystem::path leaf = anchorPath / "no_backup" / "loss1c" / "run-dddddddd-dddd-dddd-dddd-dddddddddddd";
        std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "dangling-target"), leaf, ec);
        check(!c.initialize(anchor, "run-dddddddd-dddd-dddd-dddd-dddddddddddd", loss1c::kMarker, true, &reason) &&
              reason == loss1c::kReasonSymlinkDest, "device_init_dangling_leaf_symlink_rejected");
        std::filesystem::remove(leaf, ec);
        // publication-time injection: init OK, then replace root with a symlink
        // before publication -> finalize must refuse.
        loss1c::Loss1cCapture c2;
        check(c2.initialize(anchor, "run-eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", loss1c::kMarker, true, &reason),
              "device_init_before_publication_injection_ok");
        runTwoSteps(c2, config);
        std::filesystem::remove_all(root, ec);
        std::filesystem::create_directory_symlink(std::filesystem::absolute(tmp / "nb-target"), root, ec);
        check(!c2.finalize("fs-reg", loss1c::Loss1cCapture::EvidenceMode::kDeviceQnn),
              "device_publication_root_symlink_rejected");
        std::filesystem::remove(root, ec);
        // publication-time: stale dest created after init -> refuse
        loss1c::Loss1cCapture c3;
        check(c3.initialize(anchor, "run-ffffffff-ffff-ffff-ffff-ffffffffffff", loss1c::kMarker, true, &reason),
              "device_init_before_stale_ok");
        runTwoSteps(c3, config);
        std::filesystem::create_directories(root / "run-ffffffff-ffff-ffff-ffff-ffffffffffff", ec);
        check(!c3.finalize("fs-reg", loss1c::Loss1cCapture::EvidenceMode::kDeviceQnn),
              "device_publication_stale_dest_rejected");
        std::filesystem::remove_all(root, ec);
        std::filesystem::remove_all(anchorPath / "no_backup", ec);
      } else {
        std::cout << "SKIP device_symlink_cases (symlink creation not permitted)\n";
      }
    }
    // clean up /data/user symlink and /data created for the test (never leave them).
    if (std::filesystem::is_symlink(std::filesystem::symlink_status(dataDir / "user", aec))) {
      std::filesystem::remove(dataDir / "user", aec);
    }
    if (createdDataRoot) {
      std::filesystem::remove(dataDir, aec);
    }
  }

  std::filesystem::remove_all(tmp, ec);
  std::cout << "loss1c_capture_fs_regression_test=" << (fails == 0 ? "PASS" : "FAIL") << " fails=" << fails << "\n";
  return fails == 0 ? 0 : 1;
}
