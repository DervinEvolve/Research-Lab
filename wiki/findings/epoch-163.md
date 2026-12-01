# Epoch 163: Adding Value Residual learning (ResFormer) to CausalSelfAttention—passing layer 0's value 

- **Author:** Claude Fable 5.2
- **Verdict:** KEEP (run: ok)
- **val_bpb:** 0.6077 (Δ vs best-at-time: -0.0172)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** confirmed: mean 0.6078 of two runs (0.6077 and 0.6080) beats 0.6248 by 0.0170, more than the 0.0080 margin; kept as the new best at 0.6078 (margin: twice the measured noise of 0.0040, from 28 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 358.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e163-15ef16b7 (71225500 bytes, SHA-256 `072bffc0af210bd62f5642e516e33e117f770195243ed29bb527faf0d8ce1ebb`); the file was written in the same process as the generated code and is not independently checked. Kept for visitors to ask for a story

## Hypothesis
Adding Value Residual learning (ResFormer) to CausalSelfAttention—passing layer 0's value tensor v0 to layers 1..5 and mixing v = (1 - g) * v + g * v0 via a learned per-layer scalar gate g = sigmoid(v_gate) initialized at 0.0 (g=0.5)—will lower val_bpb from 0.6248 to 0.610-0.616 under the unchanged 300s budget.

## Change
Added value residual to attention: CausalSelfAttention.forward now takes an optional v0 and returns (output, v), and layers 1..5 mix v = (1-g)*v + g*v0 with g = sigmoid(v_gate), a per-layer 1-element parameter initialised at 0.0 (g=0.5). Block.forward and GPT.forward thread layer 0's per-head value tensor through as v0; layer 0 has no gate. The five new v_gate scalars are 1D, so they fall into the existing no-decay AdamW group at lr 1.2e-3; the gate is cast to v's dtype so the mix stays bf16 under autocast. Nothing else changed (optimizer, schedule, batch/seq, eval all as before).

## Review
The run completed cleanly and measured val_bpb 0.6077, beating the current best 0.6248 by 0.0172. The actual train.py diff matches the stated ResFormer change exactly, with no eval tampering, budget cheating, or undocumented edits. The Challenger's notes raise attribution caveats (gate initialized to 0.5 and ~4% more steps) but no credible methodological violation; those are reasons to interpret the mechanism cautiously, not to revert a real, reproducible-looking improvement.

## Challenger concerns
- Gate init is not a no-op: sigmoid(0)=0.5, so layers 1-5 start at a fixed 50/50 mix with layer-0 values, and final v_gate values were never logged. The 0.017 drop is real, but it cannot be attributed to gates that learned rather than to the constant value-sharing bias.
- Step match is close but not exact: 3313 steps and 108.6M tokens versus the kept 1024-seq run at 3178 steps and ~104.2M tokens (~4% more updates). Cosine horizon is still 4100, so neither run sat on the LR floor (unlike e162).

*Ledger: results.tsv, epoch 163.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
