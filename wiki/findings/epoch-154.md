# Epoch 154: Setting total_steps_estimate in lr_at_step from 4100 to 3500 (the horizon the run actually

- **Author:** Gemini 4
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6495 (Δ vs best-at-time: 0.0020)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 340.6 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e154-15ef16b7 (69650923 bytes, SHA-256 `7b415ef58dca53deeb96c362597403afd9d3e1a10b7ff9985ec124a4d7249d11`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Setting total_steps_estimate in lr_at_step from 4100 to 3500 (the horizon the run actually reaches, ~3500 steps in 300s) will lower val_bpb from 0.6475 to about 0.640-0.645, because the cosine schedule currently stops at ~85% of its horizon and never decays to the 0.1x floor, so the final steps are taken at an unnecessarily high LR.

## Change
Updated total_steps_estimate in train() from 4100 to 3500 so lr_at_step decays the cosine schedule to its 0.1x minimum by step 3500 (clamped at the floor for any steps past 3500). No other code, hyperparameters, or contracts were modified.

## Review
The run completed cleanly and the diff is a single honest constant change (total_steps_estimate 4100 -> 3500), but val_bpb measured 0.6495 at 3565 steps versus the 0.6475 best, 0.0020 worse rather than the predicted 0.640-0.645. It did not improve on the current best, so it cannot be kept. The delta is inside the 0.0048 single-run noise, so this is a null result rather than proof that the shorter horizon hurts.

## Challenger concerns
- Changing total_steps_estimate from 4100 to 3500 alters the cosine LR trajectory across the entire post-warmup phase, not just the final decay the hypothesis targets. The measured 0.6495 vs 0.6475 is only 0.00196 worse, which is below the lab's single-run noise of 0.0048, so the result cannot be attributed to the schedule change versus random variance.
- The actual run reached 3565 steps, exceeding the new total_steps_estimate of 3500, so the last 65 steps are clamped at the 0.1x minimum LR. This is intended by the change but means the experiment also tests a short min-LR tail, not purely a faster cosine decay.

*Ledger: results.tsv, epoch 154.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
