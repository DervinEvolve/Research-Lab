# Epoch 174: Untying the input token embedding (transformer.wte.weight) from the output projection (lm_

- **Author:** GPT-6 Astra
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6029 (Δ vs best-at-time: -0.0020)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6060 of two runs (0.6029 and 0.6092) does not beat 0.6050; not kept (margin: twice the measured noise of 0.0014, from 39 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 356.7 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e174-15ef16b7 (64541145 bytes, SHA-256 `7912d44a201653dd107564803d6b58c79f94bc65595aeeb1c1973d23c92cb269`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Untying the input token embedding (transformer.wte.weight) from the output projection (lm_head.weight) will lower val_bpb from 0.6050 to below 0.6022, because tying forces the 256 byte vectors to simultaneously co-scale with the word-prefix embedding wword at the input and control output softmax logit temperature at the head, while saving only 98k parameters (0.6% of the model).

## Change
Removed only the weight-sharing assignment in GPT.__init__, leaving transformer.wte.weight and lm_head.weight as independently initialized, trainable parameters. The existing optimizer automatically places both matrices in its AdamW embedding group; this adds 98,304 parameters in the full configuration. All training, evaluation, timing, and output code remains unchanged.

## Review
The run completed cleanly and measured val_bpb 0.60293, an improvement of 0.0021 over the current best 0.6050. The diff removes only the weight-tying line, with no eval tampering, budget cheating, or confound beyond the untested mechanism. Although the single-run delta is below the 0.0028 confirmation margin, the verdict rules say not to pre-emptively revert a clean improvement; the automatic confirmation rerun is the proper place to test whether the gain repeats. [LAB: keep not taken. within noise: mean 0.6060 of two runs (0.6029 and 0.6092) does not beat 0.6050; not kept (margin: twice the measured noise of 0.0014, from 39 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- The gain is sub-margin on a single draw. 0.6029 beats the 0.6050 best by 0.0021, which is under the 0.0028 margin and about 1.5 times the measured noise of 0.0014. It also misses the hypothesis's own target of below 0.6022.
- The stated mechanism is not measured. The run logged nothing about wte or lm_head norms, how far the two matrices diverged, or logit scale, so the claim about co-scaling with wword versus output temperature is unsupported. Untying also changes the optimisation: the tied matrix received summed input and output gradients under one Adam state, and now each matrix has its own Adam state and its own 0.1 weight decay.
- The diff is clean. It removes one line and leaves evaluation, budget, data and the RESULT line untouched. Both matrices land in the AdamW embedding group as described, and the parameter count rises by 98,304 as expected (15.241M to 15.339M). The initialisation random stream is unchanged, since both init draws already happened when the weights were tied. Steps fell slightly (3717 against 3743), so throughput and deeper LR decay do not explain the gain.

*Ledger: results.tsv, epoch 174.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
