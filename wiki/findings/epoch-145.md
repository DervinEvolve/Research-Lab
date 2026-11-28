# Epoch 145: Adding one zero-initialized word-prefix-to-logits lookup table, using the existing causal 

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6624 (Δ vs best-at-time: 0.0015)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 338.0 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e145-15ef16b7 (85636105 bytes, SHA-256 `960f37362c7c7dcff88c83b56e3592a2efa285c8904c25f07e82b5313e9dd27c`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding one zero-initialized word-prefix-to-logits lookup table, using the existing causal hash keys, will reduce val_bpb to <=0.6470 within 300 seconds by letting frequent spelling continuations learn directly rather than only through six transformer blocks.

## Change
Added `self.wword_out = nn.Embedding(16381, vocab_size)` to GPT, zero-initialised after the normal init, and changed the forward pass to `logits = lm_head(x) + wword_out(keys) * letter_mask`, reusing the existing causal keys and letter mask. `check_causality` now random-fills both `wword` and `wword_out` before the future-byte perturbation asserts and re-zeros both in `finally`. Nothing else changed: the new table (+4.19M params, about 21.2M total) falls into the existing AdamW embedding group with weight decay 0.1, as the plan specified.

## Review
The run finished, but val_bpb was 0.6624 after 3589 steps, worse than the standing best of 0.6609 and far from the claimed <=0.6470. The extra 4.19M-parameter output table (21.20M params, 3576 MB) also cut steps versus the ~3680-step word-prefix baseline, so the null is confounded and does not clear the keep bar. Direct hash-to-logits spelling lookup did not help under the 300s budget.

## Challenger concerns
- The added 4.19M-parameter output table reduced training steps from ~3680 to 3589 under the fixed 300s budget. The measured 0.6624 vs 0.6609 is within noise and confounded by ~91 fewer optimization steps, so the null result cannot be attributed to the mechanism.
- Still no same-shape non-linguistic control. All word-prefix variants to date lack a control table keyed by position/random hash, so any observed effect (positive or negative) cannot be assigned to linguistic keying versus added capacity.
- The output table has 4.19M parameters but only ~117M tokens were seen; many of the 16,381 buckets are likely rarely or never updated, so the mechanism may be under-trained rather than ineffective.

*Ledger: results.tsv, epoch 145.*
