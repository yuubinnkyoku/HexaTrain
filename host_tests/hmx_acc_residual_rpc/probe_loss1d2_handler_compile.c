// SPDX-License-Identifier: Apache-2.0
// PC-only compilation harness for the ACTUAL production loss1d-2 handler
// (hmx_mode56_loss1d2.h), compiled with the narrowly scoped shim in
// hmx_loss1d2_pc_shim.h (HVX_Vector/Q6 + qurt stubs only; no runner mocks,
// no DSP emulation).  The handler's inline asm is not assembled under
// -fsyntax-only.  Compiling this file proves the production source (including
// the shared metadata writer calls, the observed case loop declarations and
// the restore loop) is syntactically/type valid.
#include "hmx_loss1d2_pc_shim.h"
#include "hmx_mode56_loss1d2.h"

/* Reference the production entry point so it is not dead-stripped from the
   compile check. */
int hmx_loss1d2_pc_compile_anchor(void) { return (int)(uintptr_t)&run_mode56_loss1d2; }

int main(void) {
  /* Only reached if the harness is linked/run; the compile check is the test. */
  return hmx_loss1d2_pc_compile_anchor() == 0 ? 1 : 0;
}
