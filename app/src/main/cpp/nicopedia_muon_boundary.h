// SPDX-License-Identifier: Apache-2.0
// Reusable shared optimizer boundary helper for the production mixed
// Original Muon + Aux Adam update step.
//
// It encapsulates the shared boundary sequence used by the training loop:
//   1. pre-dispatch (state W / momentum / gradient / effective LR / backend)
//   2. injected backend dispatch (CPU nicopedia_muon::update or an HVX-like
//      result: rpcStatus, fallback, outputFinite, early failure, error)
//   3. validation (update error, RPC status, fallback, output finiteness,
//      update health)
//   4. publication (move the validated candidate into the caller state) and a
//      truthful `published` flag
//
// An optional Observer can be attached.  It is an explicit per-run object
// (never a global singleton); production training passes none.  The helper is
// host-testable and reused by the dedicated loss-1b synthetic capture path.
#pragma once

#include "nicopedia_muon_optimizer.h"
#include "qnn/qnn_runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace phonelm::nicopedia_muon_boundary {

using Params = phonelm::qnn::TinyTransformerParameters;

// Injected backend result.  `update` is the CPU or HVX-like optimizer result;
// the remaining fields carry the transport/early-failure metadata of the
// backend call.  `earlyFailure` means the backend returned before a usable
// update result existed (e.g. HVX NOT_BUILT / transport error); the failure is
// still recorded by the boundary observer.
struct BackendResult {
  phonelm::nicopedia_muon::Result update;
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  bool earlyFailure = false;
  std::string error;
};

struct StepInput {
  const Params* preW = nullptr;
  const Params* preMomentum = nullptr;
  const Params* gradient = nullptr;
  phonelm::nicopedia_muon::Config config;
  int step = 0;
  float loss = 0.0f;
  const char* backend = "CPU";
  std::vector<std::uint32_t> batchIds;
};

struct StepOutcome {
  bool ok = false;
  bool published = false;
  bool earlyFailure = false;
  int rpcStatus = 0;
  bool fallback = false;
  bool outputFinite = true;
  bool updateError = false;
  bool healthOk = true;
  std::string error;
  phonelm::nicopedia_muon::Result update;  // valid only when ok
};

// Explicit per-run observer (never a global singleton).  `afterUpdate` is
// always called, including for early failures, with `published` truthful:
// post pointers are non-null only when the candidate was validated and moved
// into the caller state.
class Observer {
 public:
  virtual ~Observer() = default;
  virtual void beforeUpdate(const StepInput& input) = 0;
  virtual void afterUpdate(const StepOutcome& outcome, const Params* postW,
                           const Params* postMomentum) = 0;
};

struct State {
  Params parameters;
  Params momentum;
  Params adamM;
  Params adamV;
};

// CPU dispatch: production nicopedia_muon::update with the injected inputs.
inline BackendResult dispatchCpu(const State& state, const Params& gradient,
                                 const phonelm::nicopedia_muon::Config& config) {
  BackendResult result;
  result.update = phonelm::nicopedia_muon::update(
      state.parameters, gradient, state.momentum, state.adamM, state.adamV, config);
  return result;
}

// Run one optimizer boundary step.  `dispatch` is callable as
//   BackendResult dispatch(const State&, const Params& gradient,
//                          const phonelm::nicopedia_muon::Config&)
// and may be the CPU dispatch above or an HVX-like injected result.
template <typename Dispatch>
StepOutcome runStep(State& state, const Params& gradient,
                    const phonelm::nicopedia_muon::Config& config, int step,
                    float loss, const char* backend,
                    const std::vector<std::uint32_t>& batchIds,
                    Dispatch&& dispatch, Observer* observer = nullptr) {
  StepInput input;
  input.preW = &state.parameters;
  input.preMomentum = &state.momentum;
  input.gradient = &gradient;
  input.config = config;
  input.step = step;
  input.loss = loss;
  input.backend = backend;
  input.batchIds = batchIds;
  if (observer) observer->beforeUpdate(input);

  BackendResult backendResult = dispatch(state, gradient, config);
  StepOutcome outcome;
  outcome.earlyFailure = backendResult.earlyFailure;
  outcome.rpcStatus = backendResult.rpcStatus;
  outcome.fallback = backendResult.fallback;
  outcome.outputFinite = backendResult.outputFinite;
  outcome.updateError = backendResult.earlyFailure ||
                        !backendResult.update.error.empty() ||
                        !backendResult.error.empty();
  outcome.healthOk = !backendResult.earlyFailure &&
                     backendResult.update.health.gradientFinite &&
                     backendResult.update.health.momentumFinite &&
                     backendResult.update.health.normalizedFinite &&
                     backendResult.update.health.nsOutputFinite &&
                     backendResult.update.health.updateFinite &&
                     backendResult.update.health.parametersFinite;
  const bool failed = outcome.earlyFailure || outcome.rpcStatus != 0 ||
                      outcome.fallback || !outcome.outputFinite ||
                      outcome.updateError || !outcome.healthOk;
  outcome.ok = !failed;
  outcome.published = false;
  if (!failed) {
    outcome.error.clear();
    // Publication: move the validated candidate into the caller state.
    state.parameters = std::move(backendResult.update.parameters);
    state.momentum = std::move(backendResult.update.muonMomentum);
    state.adamM = std::move(backendResult.update.auxiliaryAdamM);
    state.adamV = std::move(backendResult.update.auxiliaryAdamV);
    outcome.published = true;
    outcome.update = std::move(backendResult.update);
  } else {
    if (outcome.earlyFailure) outcome.error = "EARLY_FAILURE";
    else if (outcome.rpcStatus != 0) outcome.error = "RPC_STATUS_" + std::to_string(outcome.rpcStatus);
    else if (outcome.fallback) outcome.error = "FALLBACK";
    else if (!outcome.outputFinite) outcome.error = "OUTPUT_NONFINITE";
    else if (!backendResult.update.error.empty()) outcome.error = backendResult.update.error;
    else if (!backendResult.error.empty()) outcome.error = backendResult.error;
    else if (!outcome.healthOk) outcome.error = "HEALTH_NONFINITE";
  }
  if (observer) {
    observer->afterUpdate(outcome,
                          outcome.published ? &state.parameters : nullptr,
                          outcome.published ? &state.momentum : nullptr);
  }
  return outcome;
}

}  // namespace phonelm::nicopedia_muon_boundary
