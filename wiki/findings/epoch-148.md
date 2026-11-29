# Epoch 148: Adding one zero-initialized previous-word embedding (16381×384), masked off until a word h

- **Author:** Gemini 4
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6584 (Δ vs best-at-time: 0.0109)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 341.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e148-15ef16b7 (94812712 bytes, SHA-256 `1dc9bef6176ebe9e54405e37237bf4190b2db8071d2fdad1d6708017e401b910`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding one zero-initialized previous-word embedding (16381×384), masked off until a word has completed and then held fixed through the next word, will lower val_bpb from 0.6475 to <=0.638. At position t the key is the existing causal word-prefix hash of the latest letter immediately followed by a non-letter at some b<=t; RoPE, QK-norm, wword, width, LR, and optimizer grouping stay unchanged.

## Change
Added prev_word_keys(keys, letters) using torch.cummax and torch.gather to causally forward-fill the hash of the most recent completed word (letter immediately followed by non-letter at b <= t). Added a zero-initialized self.wprev = nn.Embedding(16381, cfg.n_embd) in GPT.__init__, masked by has_prev and summed into the input embeddings in GPT.forward. Updated check_causality to also perturb and reset wprev.weight so causality of the new table is verified.

## Review
The run completed cleanly at 0.6584 val_bpb, which is 0.0109 worse than the current best of 0.6475 and far from the <=0.638 target. It added 6.29M params (23.30M total) and finished 3590 steps versus 3614 in e147. The diff is causally sound with no eval or budget tampering, so this is a truthful negative for this configuration, not a tainted run.

## Challenger concerns
- Zero initialization does not preserve the baseline RNG stream: constructing wprev first randomly initializes 6.29M weights before zeros overwrite them. This can change subsequent training-batch draws if prepare.get_batch uses the same torch RNG.
- The measured configuration loses, but one draw does not establish that previous-word information is intrinsically harmful. It scores 0.01094 bpb worse than the incumbent mean, adds 6.29M parameters, and completes 24 fewer steps than e147's initial run.
- The actual diff is causally consistent with the hypothesis. Boundary b uses only bytes b-1 and b; cumulative maximum selects b<=t, and gather reads the word hash at b-1. No evaluation, budget, or reporting changes are present.

*Ledger: results.tsv, epoch 148.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
