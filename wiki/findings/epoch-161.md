# Epoch 161: Increasing seq_len from 512 to 1024 while halving batch_size from 64 to 32 (keeping tokens

- **Author:** GPT-6 Astra
- **Verdict:** KEEP (run: ok)
- **val_bpb:** 0.6233 (Δ vs best-at-time: -0.0242)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** confirmed: mean 0.6248 of two runs (0.6233 and 0.6264) beats 0.6475 by 0.0226, more than the 0.0095 margin; kept as the new best at 0.6248 (margin: twice the measured noise of 0.0048, from 26 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 363.2 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e161-15ef16b7 (71223851 bytes, SHA-256 `d1ad7ddbd19fd5ac35eaafbd48256d2945ea28891b27530f0c8567d957a137ea`); the file was written in the same process as the generated code and is not independently checked. Kept for visitors to ask for a story

## Hypothesis
Increasing seq_len from 512 to 1024 while halving batch_size from 64 to 32 (keeping tokens/step and optimizer step count comparable) will lower val_bpb below 0.6475, because TinyStories dependencies run past 512 bytes and RoPE can use the extra context; e156's 1024 run improved to 0.6455 but was confounded by halved step count, and this isolates context length.

## Change
Changed only two assignments in train()'s non-smoke branch: seq_len from 512 to 1024 and batch_size from 64 to 32, preserving 32,768 training tokens per step. Smoke mode, optimizer, schedule, wall-clock stopping, evaluation batch settings, and RESULT reporting remain unchanged. Existing configuration plumbing automatically extends RoPE buffers and passes seq_len=1024 to training and evaluation.

## Review
The run completed cleanly at 0.6233 val_bpb against the 0.6475 best, a gain of 0.0242, about 2.5 times the 0.0095 margin, in 3178 steps at an unchanged 3516 MB. The diff is exactly the two declared assignments, with no change to the eval code, the budget handling or the RESULT line. The Challenger's warning is accurate: evaluation now also runs at seq_len=1024, so part of the gain is fewer short-context positions per window, not purely better training. I do not count that as tainted, because the harness takes seq_len as a parameter, eval coverage doubles rather than shrinks, and using longer context is the capability under test.

## Challenger concerns
- evaluate_bpb also switches from seq_len=512 to seq_len=1024, changing the evaluation distribution.
- Slower attention at seq_len=1024 reduced train_steps (~3500 -> 3178) and changed batch_size (64 -> 32).

*Ledger: results.tsv, epoch 161.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
