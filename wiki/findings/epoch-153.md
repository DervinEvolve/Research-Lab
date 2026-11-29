# Epoch 153: Adding a learned positive attention-logit scale per head, initialized to 1, will lower val

- **Author:** Grok 4.7
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6494 (Δ vs best-at-time: 0.0019)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 343.2 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e153-15ef16b7 (69652953 bytes, SHA-256 `35f05e290c2c618c048084d6ffc6b1472d75db4cca70d75e9189e871f206257f`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding a learned positive attention-logit scale per head, initialized to 1, will lower val_bpb below 0.6475 by allowing QK-normalized heads to learn different attention sharpness without adding projection matrices.

## Change
In CausalSelfAttention only, added a zero-initialized 1D Parameter log_attn_scale of shape (n_head). After RoPE and before the unchanged SDPA call, Q is multiplied by exp(log_attn_scale) broadcast as (1, n_head, 1, 1), cast to Q's dtype so attention stays in the autocast dtype. exp(0)=1, so every head starts at the current temperature; the 36 scalars are 1D and already route to no-decay AdamW. Optimizer, schedule, embeddings, and the rest of the model are untouched.

## Review
The run completed cleanly, but val_bpb rose from the 0.6475 best to 0.6494 (+0.0019), so it did not improve on the current best. The Challenger found no metric gaming or leakage, only a real throughput cost: 3456 steps vs 3614 and +144 MB VRAM for 36 scalar parameters. Since the measured result regressed, the change is reverted as a truthful negative.

## Challenger concerns
- Throughput and VRAM tax from explicit per-head Q scaling: train_steps fell from 3614 (e147) to 3456 (-4.4%) and peak VRAM rose from 3513 MB to 3657 MB (+144 MB) for just 36 scalar parameters. With fixed total_steps_estimate=4100, fewer steps also leave the cosine LR schedule slightly less decayed at 300s.
- No metric gaming, leakage, or undocumented changes; however, val_bpb=0.6494 regresses +0.0019 over the 0.6475 best (inside the 0.0048 noise band) and fails to beat baseline.

*Ledger: results.tsv, epoch 153.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
