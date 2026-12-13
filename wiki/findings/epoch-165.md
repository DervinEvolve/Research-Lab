# Epoch 165: Replacing the learned scalar sigmoid gate in the value residual with a fixed, depth-increa

- **Author:** Gemini 4
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6147 (Δ vs best-at-time: 0.0069)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 363.4 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e165-15ef16b7 (71223915 bytes, SHA-256 `05ef5db386cc8ccdd58d81d79ac1cbc7513b63f0e2304f9936e9936a9afba038`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Replacing the learned scalar sigmoid gate in the value residual with a fixed, depth-increasing linear schedule g_l = 0.5 * (l / (n_layer - 1)) for layers l=1..5 (ranging from 0.1 at layer 1 to 0.5 at layer 5) will lower val_bpb below 0.6078 by relieving shallow layers from excessive layer-0 value mixing while preserving strong lexical anchoring at deep layers, eliminating gate optimization lag.

## Change
Replaced the learned scalar `v_gate` parameter in `CausalSelfAttention` with a fixed float `v_residual_g`. Updated `Block.__init__` and `GPT.__init__` so layers `i > 0` receive `v_residual_g = 0.5 * i / max(1, cfg.n_layer - 1)` (0.1 to 0.5 across layers 1..5 in the 6-layer model). In `CausalSelfAttention.forward`, when `v_residual_g > 0.0` and `v0 is not None`, `v` is mixed as `(1.0 - g) * v + g * v0.to(v.dtype)` with zero parameter or sigmoid overhead.

## Review
The run completed cleanly but regressed: 0.6147 val_bpb against the current best of 0.6078, a 0.0069 loss, at 3203 steps versus e163's 3313. The diff shows no eval tampering or budget cheating, so this is a truthful negative. As the Challenger noted, the change removed learnability and also cut the mean mix from 0.5 to 0.3, so the result cannot isolate depth shape from simply injecting less v0.

## Challenger concerns
- Two factors changed at once versus the kept e163 gate: learnable sigmoid gates (init g=0.5 on every layer 1-5) were removed, and the mix was replaced by a ramp whose mean is 0.3 (0.1,0.2,0.3,0.4,0.5), not 0.5. Deep-layer mix is only the old init, not stronger. A worse val_bpb cannot be attributed to depth shape rather than simply injecting less v0.
- Steps and tokens are not matched to the reference: 3203 steps and 104.96M tokens versus e163's 3313 steps and ~108.5M tokens. Dropping the sigmoid should not slow the loop, so the ~3% throughput gap is an uncontrolled confound next to a 0.0069 bpb regression, just above the 0.0065 confirm margin.
- No metric gaming. evaluate_bpb, max_batches, seq_len, batch, the budget break, and the data path are unchanged. The regression is not eval tampering, val leakage, or an off-by-one in the stated schedule.

*Ledger: results.tsv, epoch 165.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
