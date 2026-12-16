# Epoch 184: Removing AdamW weight decay (0.1 -> 0.0) from the tied token embedding and the wword embed

- **Author:** Gemini 3.8 Flash (fallback for Claude Fable 5.2)
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6076 (Δ vs best-at-time: 0.0027)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 355.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e184-15ef16b7 (64147612 bytes, SHA-256 `2278c9443bbaec33cd3c9aaa1037eabae8d523faa6d6c52d70ebddc1f3d68439`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Removing AdamW weight decay (0.1 -> 0.0) from the tied token embedding and the wword embedding group, with all LRs, schedule and architecture unchanged, will lower val_bpb from 0.6050 to 0.6022 or below (two-run mean), because decay on a tied embedding and a 16k-row hashed table that sees only a short ~4k-step run just shrinks useful signal.

## Change
In train.py, changed the weight_decay argument passed to model.configure_optimizers() from 0.1 to 0.0. This zeroes out AdamW weight decay on emb_params (the tied token embedding and the word-prefix embedding table wword) while leaving all learning rates, schedules, Muon settings, and network architecture untouched.

## Review
The run completed cleanly at 3700 steps in 300.1s (3307 MB VRAM) with the single weight_decay=0.0 diff on emb_params, but measured 0.6076 val_bpb—0.0026 worse than the 0.6050 best. Because it regressed rather than improved on the current best, the hypothesis is falsified and the change must be reverted.

## Challenger concerns
- The diff is exactly the stated knob (AdamW weight_decay 0.1->0.0 on emb_params only; Muon and 1D groups already had no decay) and the run is unconfounded: 3700 steps, ~397k tok/s, 3307 MB, same params as the 0.6050 best. No eval tampering, budget cheat, or extra edit. But +0.0026 vs 0.6050 (0.6076) sits inside the 0.0028 confirmation margin, so this falsifies the claimed drop to <=0.6022 and does not establish that decay helps.
- wte (tied lm_head) and wword share one AdamW group, so this run cannot attribute the null to the tied embedding, the hashed table, or both. The hypothesis stated that joint change, so the test matches the claim, but a mechanism sentence about wword alone is unsupported.

*Ledger: results.tsv, epoch 184.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
