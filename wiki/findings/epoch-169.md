# Epoch 169: Doubling the attention-logit scale in every layer, from the SDPA default 1/sqrt(head_dim) 

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6185 (Δ vs best-at-time: 0.0107)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 365.4 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e169-15ef16b7 (71225500 bytes, SHA-256 `9e9c88f0aed6611fc6579702fa1e6d7bdaaa21fea189466419d18fa7827d2fde`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Doubling the attention-logit scale in every layer, from the SDPA default 1/sqrt(head_dim) to 2/sqrt(head_dim), will lower val_bpb below 0.602 by allowing sharper retrieval over 1024-byte contexts despite unit-RMS queries and keys. Change only the scaled_dot_product_attention call to pass scale=2.0 / math.sqrt(q.size(-1)); retain all other settings.

## Change
In CausalSelfAttention.forward, the F.scaled_dot_product_attention call now passes scale=2.0 / math.sqrt(q.size(-1)) instead of relying on the SDPA default of 1/sqrt(head_dim). This is the only change; q.size(-1) is already the head dimension (64), and math is already imported at module top. All other settings—architecture, value residual, optimizer, LR schedule, budgets, and the RESULT contract—are untouched.

## Review
Doubling the SDPA logit scale to 2/sqrt(head_dim) raised val_bpb from 0.6078 to 0.6185 at 3177 steps (about 4% fewer than e163's 3313) with params and VRAM unchanged at 17.01M / 3636 MB. The diff is a single clean scale= kwarg, so the regression is real, not a confound. Sharper softmax from step 0 hurts byte-level retrieval under the current QK RMSNorm and value-residual setup.

## Challenger concerns
- Uniform 2x logit scaling across all 6 layers forces sharp softmax from step 0, starving early byte-aggregation layers.
- Slightly lower step count (3177 vs 3313 in e163 and 3315 in e168, ~4.1% fewer steps) alongside explicit SDPA scale kwarg.
- Clean single-variable isolation with no metric gaming or undocumented edits.

*Ledger: results.tsv, epoch 169.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
