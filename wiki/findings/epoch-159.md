# Epoch 159: Orthogonalizing the Q, K, and V update blocks independently inside Muon, instead of jointl

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6453 (Δ vs best-at-time: -0.0022)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6456 of two runs (0.6453 and 0.6459) beats 0.6475 by 0.0019, not more than the 0.0095 margin; not kept (margin: twice the measured noise of 0.0048, from 23 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 341.4 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e159-15ef16b7 (69650923 bytes, SHA-256 `04ef044ff215edec87968fcd70ee3187552c2cf81aa96c12ad9366a729ffea2f`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Orthogonalizing the Q, K, and V update blocks independently inside Muon, instead of jointly orthogonalizing each packed c_attn.weight update, will reduce val_bpb below 0.6475 under the unchanged 300-second budget by removing cross-projection competition in the optimizer.

## Change
configure_optimizers now puts transformer.h.*.attn.c_attn.weight in its own Muon param group with split=3; all other block matrices stay in a split=1 group. In Muon.step, split groups keep the packed momentum buffer and Nesterov update, then chunk it into three contiguous row blocks (Q, K, V), run the same 5-step zeropower_ns on each, scale each by its own aspect ratio (1.0, since blocks are square) and concatenate. Model, init, AdamW, LR schedule, batch/context and eval are untouched. This file has not been run, including under --smoke.

## Review
The run completed cleanly in 300.1s (3482 steps, 3513 MB VRAM) and achieved 0.6453 val_bpb, improving on the 0.6475 best by 0.0022 with no eval, data, or budget tampering. Per lab rules, a clean run beating the current best must be kept to allow the automatic confirmation rerun rather than pre-emptively reverted for being within the 0.0095 margin. We note the Challenger's caveat that splitting c_attn also changed its aspect-ratio scaling from sqrt(3) to 1.0. [LAB: keep not taken. within noise: mean 0.6456 of two runs (0.6453 and 0.6459) beats 0.6475 by 0.0019, not more than the 0.0095 margin; not kept (margin: twice the measured noise of 0.0048, from 23 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- The diff matches the stated change and does not touch eval, data, loss, or the budget, but it is not a pure test of cross-projection coupling. Joint Muon scales the (1152,384) c_attn update by sqrt(3); split NS scales each square (384,384) block by 1.0. QKV step size fell ~1.73x while every other matrix was unchanged, so a bpb move cannot be attributed to independent orthogonalization alone.
- 0.64526 is only 0.0022 below the 0.6475 best: less than the 0.0048 run noise and far inside the 0.0095 confirmation margin. A repeat equal to this draw still averages ~0.645 and cannot become the new best (needs mean < 0.638). The same band already showed up as within_noise (0.6456/0.6462). Steps (3482) and VRAM (3513) match the best, so this is not a throughput artifact either.

*Ledger: results.tsv, epoch 159.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
