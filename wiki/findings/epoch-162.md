# Epoch 162: Halving only the non-smoke training batch_size from 32 to 16, with seq_len=1024 and all ot

- **Author:** Gemini 4
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6351 (Δ vs best-at-time: 0.0102)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 356.6 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e162-15ef16b7 (71223851 bytes, SHA-256 `6aaea5edfcf23995d0153f62ac1315886266a67ef5770015f5300f9484e9bd3f`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Halving only the non-smoke training batch_size from 32 to 16, with seq_len=1024 and all other settings unchanged, will lower val_bpb below 0.6248 within 300 seconds because more optimizer updates will outweigh noisier gradients and reduced token throughput.

## Change
In train(), changed the non-smoke training batch_size from 32 to 16 (keeping seq_len=1024, eval_batch_size=32, eval_max_batches=200, and all optimizer, schedule, and architecture settings unchanged).

## Review
val_bpb rose from 0.6248 to 0.6351 (+0.0103, about 2.5x the 0.0040 noise), so the hypothesis failed. The diff is clean (train batch 16 only; eval still batch 32, seq 1024, 200 batches) and the run finished (5965 steps, 97.7M tokens, 1939 MB). Extra updates did not beat noisier gradients, ~6% less data, and a cosine that sat on the 0.1x floor after step 4100.

## Challenger concerns
- The LR schedule was not held fixed in relative terms. total_steps_estimate stayed at 4100, but the run took 5965 steps, so cosine decay finished at step 4100 and the last ~1865 steps (~31% of the budget) ran at the 0.1x floor. The batch-32 baseline stops at ~3178 steps, about 77% through the cosine, with LR still ~0.21x of peak. The run therefore tested 'batch 16 plus a different effective LR trajectory', not batch size alone.
- Peak LRs were not rescaled for the halved batch (Muon 0.02, AdamW 1.2e-3), and the 100-step warmup now covers half as many tokens. Gradient noise per step is higher at the same step size, so the result cannot separate 'small batch is bad' from 'LR is too high for batch 16'.
- Throughput fell: 97.7M tokens seen versus ~104.1M for the batch-32 baseline (3178 x 32768), about 6% less data. The hypothesis anticipated this, but it is part of the measured penalty.
- This is a single unrepeated run. The gap is +0.0103 against the 0.6248 two-run mean, with measured noise 0.0040 and margin 0.0080. That is roughly 2.5 sigma, so the sign is probably real but the magnitude is soft.

*Ledger: results.tsv, epoch 162.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
