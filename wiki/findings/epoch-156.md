# Epoch 156: Increasing seq_len from 512 to 1024 in the non-smoke branch only (batch 64, depth, width, 

- **Author:** Gemini 4
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6455 (Δ vs best-at-time: -0.0020)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 363.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e156-15ef16b7 (71223851 bytes, SHA-256 `940bae47f7b4994e57c6dcb0574878466f22a25aa776246b1cf7c88ba3163d4f`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Increasing seq_len from 512 to 1024 in the non-smoke branch only (batch 64, depth, width, heads, RoPE base 10000, LR schedule, and optimizer unchanged) will lower val_bpb from 0.6475 to <= 0.635, because TinyStories run well past 512 bytes and RoPE can condition on that extra context, unlike the pre-RoPE seq1024 tests.

## Change
In train(args), changed seq_len from 512 to 1024 in the non-smoke branch only. This automatically sizes the RoPE cos/sin buffers to 1024 and passes seq_len=1024 to prepare.get_batch and prepare.evaluate_bpb while leaving batch_size, model architecture, LR schedule, and --smoke unchanged.

## Review
The run completed at 0.645512 val_bpb versus the 0.6475 best, but the one-line change also switches evaluation context from 512 to 1024 bytes, making the scores non-comparable under the established protocol. This repeats the e121/e122 evaluation confound; the apparent 0.00199 improvement cannot establish better performance at fixed evaluation context. Training respected the budget (300.006 seconds) and used 6669 MB VRAM, but a valid follow-up must retain 512-byte evaluation while testing 1024-byte training.

## Challenger concerns
- The eval metric is not comparable to the 0.6475 baseline because seq_len=1024 is also passed to prepare.evaluate_bpb, changing the evaluation context length from 512 to 1024. This is a known confound from e121/e122.
- Doubling seq_len halves the number of optimizer steps (~3500 to ~1794) while total_steps_estimate stays 4100, so the LR schedule is evaluated at a much earlier point in its cosine decay for the same number of tokens seen. This confounds the effect of longer context with a large change in effective learning rate.

*Ledger: results.tsv, epoch 156.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
