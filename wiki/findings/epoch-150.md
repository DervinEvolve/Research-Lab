# Epoch 150: Adding an elementwise sigmoid gate (y = y * sigmoid(c_gate(x)), where c_gate is a 384->384

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6595 (Δ vs best-at-time: 0.0120)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 356.2 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e150-15ef16b7 (73193113 bytes, SHA-256 `a4f9d0636869b2591d2ac6890f02bb84061c2ec004891c34cc2a7e7726416463`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding an elementwise sigmoid gate (y = y * sigmoid(c_gate(x)), where c_gate is a 384->384 linear projection) to the output of scaled_dot_product_attention before c_proj in every CausalSelfAttention layer will lower val_bpb from 0.6475 to <= 0.6355 within 300 seconds by introducing non-linearity between V and c_proj and suppressing forced softmax attention mass when no prior byte is relevant.

## Change
Added a 384->384 linear projection c_gate to CausalSelfAttention and applied y = y * sigmoid(c_gate(x)) to the attention output after the SDPA transpose/view and before c_proj. No other architecture, optimizer, data, or training-loop changes were made.

## Review
The run completed but scored 0.65948 val_bpb versus the 0.6475 best, a regression of 0.01198. The diff is causal and leaves evaluation, data, and budget enforcement untouched. Throughput fell to 2,985 steps versus 3,614, leaving the fixed cosine schedule less annealed; this rejects the implementation under the 300-second budget, without establishing that attention gating itself is ineffective.

## Challenger concerns
- Throughput confound: the run reached only 2985 steps against 3614 for the e147 best (-17%, about 326k tok/s versus roughly 395k). One 384x384 linear plus a sigmoid per layer should not cost that much on its own. Likely contributors are six extra Muon matrices (each with 5 Newton-Schulz iterations per step), the extra elementwise ops in the compiled graph, or GPU contention. The result measures 'gate at 17% fewer steps', not the gate mechanism at equal compute.
- Schedule truncation confound: total_steps_estimate is fixed at 4100, so stopping at step 2985 leaves the cosine at about 72% progress, with LR near 26% of peak. The baseline ends near 88% progress, about 13% of peak. The slower model was therefore also evaluated before its LR had annealed, which adds to the step deficit.
- Undocumented optimizer routing and init: c_gate.weight is 2D under transformer.h, so it silently goes to Muon at lr 0.02 with orthogonalized updates. It is initialised at std 0.02, so every gate starts near 0.5 and halves the attention output; with c_proj also small at init, this slows the early attention signal. Neither choice was stated in the hypothesis, and Muon's fixed-spectral-norm updates can drive the sigmoid input scale quickly.
- Integrity check on the diff: it matches the stated change exactly. The gate reads x at the same position (post-ln_1), so it is causal. The evaluation call, budget loop and data path are untouched. The 0.6595 result is +0.0120 above the 0.6475 best, about twice the 0.0059 noise, so it is a real regression for this implementation and not a bad draw.

*Ledger: results.tsv, epoch 150.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
