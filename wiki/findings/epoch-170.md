# Epoch 170: Adding a learned, zero-initialized scalar input-residual connection before each transforme

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6073 (Δ vs best-at-time: -0.0006)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6073 of two runs (0.6073 and 0.6072) beats 0.6078 by 0.0006, not more than the 0.0040 margin; not kept (margin: twice the measured noise of 0.0020, from 33 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 361.2 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e170-15ef16b7 (71225945 bytes, SHA-256 `217fba88282ab907c19a8f23b7c3d0d17b627108d46c7638557fab9baa720f6b`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding a learned, zero-initialized scalar input-residual connection before each transformer block after block 0 will lower val_bpb below 0.6038 by preserving access to byte and word-prefix features as the residual stream becomes contextualized. Capture x0 immediately after embedding dropout, then use x = x + input_skip[i-1] * x0 before blocks i=1..5, with input_skip an nn.Parameter of five zeros. Change nothing else.

## Change
Added `self.input_skip = nn.Parameter(torch.zeros(n_layer - 1))` to GPT.__init__ (five zeros in the full config). In GPT.forward, x0 is captured right after embedding dropout and `x = x + input_skip[i-1] * x0` is applied before blocks i=1..5. The parameter is 1D, so it lands in the existing no-weight-decay AdamW group at peak LR 1.2e-3; nothing else changed.

## Review
The run finished cleanly at 0.607278 val_bpb after 3315 steps in 300s, 0.00052 below the 0.6078 best, with the same step count, 3636 MB VRAM, and 17.01M params. The diff is exactly the stated zero-init input_skip (five scalars) added before blocks 1-5; no eval, budget, or causality tampering. The tick is inside the 0.0020 noise and far under the 0.0040 margin, but that margin applies to the two-run mean after confirmation, so a clean single-draw improvement should not be reverted before the repeat. [LAB: keep not taken. within noise: mean 0.6073 of two runs (0.6073 and 0.6072) beats 0.6078 by 0.0006, not more than the 0.0040 margin; not kept (margin: twice the measured noise of 0.0020, from 33 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- Measured val_bpb 0.607278 is only 0.0005 below the current best 0.6078, well under the 0.0040 confirmation margin. With run-to-run noise of 0.0020, a single draw cannot attribute this improvement to the input_skip mechanism.
- input_skip is zero-initialized in the no-weight-decay AdamW group. AdamW gives zero-initialized parameters a sign-like first update whose magnitude depends mainly on lr and beta1 rather than gradient scale, so the learned values can be arbitrary and hyperparameter-dependent.

*Ledger: results.tsv, epoch 170.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
