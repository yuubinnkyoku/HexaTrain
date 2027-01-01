// SPDX-License-Identifier: Apache-2.0
// loss-1c: dedicated headless Android debug/instrumentation-only fixed
// synthetic QNN HTP backward -> production HVX 8-worker Original Muon + Aux
// Adam capture.
//
// This entry is NOT reachable from normal training: only the dedicated
// headless instrumentation test calls it through the JNI bridge, with an
// explicit fresh private-sandbox output root.  No corpus is read and no
// normal-training hook exists.
#pragma once

#include <string>

namespace phonelm::loss1c {

// Runs the fixed synthetic capture (2 batches of 8, LCG x0=20270102,
// headwise_g1_sigmoid seed 1 initializer, fixed effective LR 0.005/0.0022,
// momentum 0.95, NS5, Nesterov, zero initial momentum/Adam states) through
// the QNN HTP generalized training graph and the production HVX 8-worker
// Original Muon + Aux Adam boundary, capturing layer-9 six Muon matrices.
//
// `outputRoot` must be an explicit absolute path under the app private
// sandbox ending in "loss1c" or "loss1c-capture"; `outputName` is a fresh
// single path component.  Returns a plain-text report (no private data).
std::string runHeadlessCapture(const std::string& outputRoot,
                               const std::string& outputName);

}  // namespace phonelm::loss1c
