# Epoch 152: Giving the zero-initialised word-prefix table `wword` its own AdamW group at 3x the learni

- **Author:** GPT-6 Astra
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6469 (Δ vs best-at-time: -0.0006)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6462 of two runs (0.6469 and 0.6456) beats 0.6475 by 0.0013, not more than the 0.0118 margin; not kept (margin: twice the measured noise of 0.0059, from 21 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 340.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e152-15ef16b7 (69650923 bytes, SHA-256 `5879bf2738898e5076ce9b7f5ae5a7a78f7220242297d09d90b50df8ea748fa8`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Giving the zero-initialised word-prefix table `wword` its own AdamW group at 3x the learning rate (peak 3.6e-3) will lower val_bpb from 0.6475 to about 0.640-0.646. Its weight decay drops to 0.033 so the lr*wd shrinkage is unchanged, and the tied wte/lm_head, the norms and Muon stay exactly as they are. The mechanism: wword is a sparse 16381-row table starting from zero, most rows get gradient rarely, and at the shared 1.2e-3 the rare-word rows stay under-trained within ~3600 steps.

## Change
Only GPT.configure_optimizers changed: wword.weight now has a separate AdamW group with lr_mult=3.0 and weight_decay=weight_decay/3.0. This gives a peak LR of 3.6e-3 and decay of 0.033333..., preserving its scheduled lr*wd shrinkage exactly rather than rounding to 0.033. All other parameter groups, initialization, training, evaluation, and output contracts remain unchanged.

## Review
The run completed cleanly in 300.0s (3,615 steps, 3,513 MB VRAM, 17.010M params) and scored 0.6469 val_bpb, improving on the 0.6475 current best by 0.0006. The diff is strictly isolated to configure_optimizers (wword.weight lr_mult=3.0, weight_decay/3.0) with no confounds or tampering. Per lab rules, we do not pre-emptively revert a clean improvement on a single draw; keeping advances it to the automatic confirmation rerun. [LAB: keep not taken. within noise: mean 0.6462 of two runs (0.6469 and 0.6456) beats 0.6475 by 0.0013, not more than the 0.0118 margin; not kept (margin: twice the measured noise of 0.0059, from 21 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- The 0.0006 edge over the 0.6475 best is inside measured noise (0.0059) and worse than e147's own confirmation redraw (0.6467). Steps (3615 vs 3614), params (17.010M), and VRAM match, so 0.6469 is a redraw of the current best, not evidence that 3x wword LR worked. The predicted band 0.640-0.646 was missed.
- lr_mult=3 hits every wword row, not the rare hashes the hypothesis blames. Hot prefixes (short a-z / common stems, which dominate TinyStories letter positions) get the same 3.6e-3 peak as cold rows. A null cannot kill the sparse-row story, and a flicker cannot confirm it. Row-hit counts were never measured. The wd/3 control is implemented correctly (lr*wd unchanged) and is not the confound.

*Ledger: results.tsv, epoch 152.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
