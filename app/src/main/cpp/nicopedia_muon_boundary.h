// SPDX-License-Identifier: Apache-2.0
// Reusable shared optimizer boundary helper for the production mixed
// Original Muon + Aux Adam update step.
//
// It encapsulates the shared boundary sequence used by the training loop:
//   1. pre-dispatch (state W / momentum / gradient / effective LR / backend)
//   2. injected backend dispatch (CPU nicopedia_muon::update or an HVX-like
//      result: rpcStatus, fallback, outputFinite, early failure, error);
//      the dispatch receives a const view of the caller state and cannot
//      mutate it
//   3. validation of the candidate (update error, RPC status, fallback, output
//      finiteness, update health flags AND an independent structural/finite
//      check of the candidate parameter / momentum / Adam M / Adam V state
//      against the matching input state registry)
//   4. publication: only a fully validated candidate is moved into the caller
//      state; `published` is set true only after that move actually happened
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
  bool candidateValid = true;
  std::string error;
  phonelm::nicopedia_muon::Result update;  // valid only when ok
};

// Explicit per-run observer (never a global singleton).  `afterUpdate` is
// always called, including for early failures, with `published` truthful:
// post pointers are non-null only when the candidate was validated and moved
// into the caller state.  The observer only observes; it cannot change the
// publication status returned by runStep.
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

// Independent structural and finite validation of one candidate state against
// the matching input state.  It does not rely on the backend's health flags:
// every registry entry must have the same name, role and shape as the input
// state (empty optimizer slots are legitimate when empty on both sides), the
// same element count, and finite values.
inline bool candidateStateValid(const Params& expected, const Params& candidate,
                                std::string* reason = nullptr) {
  const auto e = phonelm::tiny_lm::parameterRegistry(expected);
  const auto c = phonelm::tiny_lm::parameterRegistry(candidate);
  if (e.size() != c.size()) {
    if (reason) *reason = "CANDIDATE_REGISTRY_SIZE";
    return false;
  }
  for (std::size_t i = 0; i < e.size(); ++i) {
    if (e[i].name != c[i].name || e[i].role != c[i].role ||
        e[i].shape != c[i].shape) {
      if (reason) *reason = "CANDIDATE_REGISTRY_IDENTITY:" + e[i].name;
      return false;
    }
    const auto& ev = *e[i].values;
    const auto& cv = *c[i].values;
    if (ev.size() != cv.size()) {
      if (reason) *reason = "CANDIDATE_REGISTRY_LENGTH:" + e[i].name;
      return false;
    }
    for (const float v : cv) {
      if (!std::isfinite(v)) {
        if (reason) *reason = "CANDIDATE_NONFINITE:" + e[i].name;
        return false;
      }
    }
  }
  return true;
}

// Validate the four candidate states (parameters, momentum, Adam M, Adam V)
// against the caller state.  Returns false and sets `reason` on any mismatch.
inline bool candidateValid(const State& state, const phonelm::nicopedia_muon::Result& candidate,
                           std::string* reason = nullptr) {
  if (!candidateStateValid(state.parameters, candidate.parameters, reason)) return false;
  if (!candidateStateValid(state.momentum, candidate.muonMomentum, reason)) return false;
  if (!candidateStateValid(state.adamM, candidate.auxiliaryAdamM, reason)) return false;
  if (!candidateStateValid(state.adamV, candidate.auxiliaryAdamV, reason)) return false;
  return true;
}

// Run one optimizer boundary step.  `dispatch` is callable as
//   BackendResult dispatch(const State&, const Params& gradient,
//                          const phonelm::nicopedia_muon::Config&)
// and may be the CPU dispatch above or an HVX-like injected result.  It
// receives a const view of the state and cannot modify the caller state.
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

  const State& constState = state;
  BackendResult backendResult = dispatch(constState, gradient, config);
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
  bool failed = outcome.earlyFailure || outcome.rpcStatus != 0 ||
                outcome.fallback || !outcome.outputFinite ||
                outcome.updateError || !outcome.healthOk;
  std::string candidateReason;
  if (!failed) {
    // Independent validation of the candidate state BEFORE any move: the
    // backend's success flags are not trusted on their own.
    if (!candidateValid(constState, backendResult.update, &candidateReason)) {
      failed = true;
      outcome.candidateValid = false;
    }
  }
  outcome.ok = !failed;
  outcome.published = false;
  if (!failed) {
    outcome.error.clear();
    // Publication: move the validated candidate into the caller state, then
    // set published=true only after the moves actually happened.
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
    else if (!outcome.candidateValid) outcome.error = candidateReason;
    else outcome.error = "VALIDATION_FAILED";
  }
  if (observer) {
    observer->afterUpdate(outcome,
                          outcome.published ? &state.parameters : nullptr,
                          outcome.published ? &state.momentum : nullptr);
  }
  return outcome;
}

}  // namespace phonelm::nicopedia_muon_boundary
