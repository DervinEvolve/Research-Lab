# Epoch 160: Raising Muon momentum from 0.95 to 0.98 for the block matrices will lower val_bpb below 0.

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6659 (Δ vs best-at-time: 0.0184)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 353.6 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e160-15ef16b7 (69650923 bytes, SHA-256 `3ca62e3e4cafad250f0792dd61ce172565e9d57d69b443428adc0fb32bd5d382`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Raising Muon momentum from 0.95 to 0.98 for the block matrices will lower val_bpb below 0.6475 (to about 0.640-0.645), because the ~3500-step run at batch 64x512 has noisy per-step gradients, and a longer Nesterov averaging window should cut that noise and improve the orthogonalized update direction.

## Change
In train(), the call to model.configure_optimizers now passes muon_momentum=0.98 instead of the default 0.95. This changes only the momentum used by the Muon optimizer for the 2D block matrices (transformer.h.*); AdamW and all other settings remain untouched.

## Review
Raising muon_momentum from 0.95 to 0.98 regressed val_bpb to 0.6659 (at 3347 steps in 300.0s), which is 0.0184 worse than the 0.6475 current best. The diff is clean and isolated, so this is a clear negative result under the fixed 300s budget.

## Challenger concerns
- The diff cleanly isolates Muon momentum, but the slower run limits mechanistic attribution. At 3347 steps, it receives fewer updates and reaches a higher final learning rate on the unchanged 4100-step schedule than recent ~3500-step runs. The fixed-budget result is valid; the regression cannot be assigned entirely to momentum-induced directional lag.
- Longer averaging does not guarantee a better orthogonalized update. Raising momentum changes the history/current-gradient mixture before nonlinear Newton–Schulz normalization and can increase directional lag. This is an intended optimizer change, not evidence of an implementation error.

*Ledger: results.tsv, epoch 160.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
