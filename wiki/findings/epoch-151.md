# Epoch 151: Reducing the AdamW learning rate for embedding parameters (wte, wword, lm_head) by half (l

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6571 (Δ vs best-at-time: 0.0096)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 350.7 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e151-15ef16b7 (69650923 bytes, SHA-256 `94d6a56767180d3aee084fbe09d91300cdabaa2be1f02dc94438337446a31aa4`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Reducing the AdamW learning rate for embedding parameters (wte, wword, lm_head) by half (lr_mult=0.5) while keeping Muon block LR at 0.02 will lower val_bpb by >0.005 because the embeddings currently train at the same LR as 1D norms but have much larger parameter counts and gradients, causing instability.

## Change
In GPT.configure_optimizers, the AdamW embedding group (tied wte/lm_head and wword) now has lr_mult 0.5 instead of 1.0, so its peak LR is 6e-4 and it follows the same warmup/cosine shape. The 1D norm-weight group stays at 1.2e-3 and Muon stays at 0.02. Nothing else changed apart from a one-line comment; the file was not run here.

## Review
Measured val_bpb is 0.6571 after 3340 steps versus the 0.6475 best — 0.0096 worse, not the hypothesized >0.005 gain. The diff is a clean single change (emb lr_mult 1.0→0.5; Muon 0.02 and norm LR unchanged) with no eval tampering, so the negative is real. Halving embedding AdamW LR also halves decoupled weight-decay shrinkage, and it still regressed.

## Challenger concerns
- The result misses the hypothesis: 0.65707 is 0.00957 worse than the 0.6475 best. However, this single run does not establish that halving embedding LR intrinsically hurts.
- Halving AdamW LR also halves per-step decoupled weight-decay shrinkage for embeddings. This is a valid single hyperparameter intervention, but not a pure test of gradient-update stability.
- The proposed instability mechanism is unsupported: larger parameter counts or gradients alone do not imply excessive AdamW updates, and the experiment changes both the tied byte/output table and the zero-initialized prefix table together.
- The actual diff is clean and implements the stated LR intervention. No evaluation changes, leakage, budget bypass, or undocumented model changes are visible.

*Ledger: results.tsv, epoch 151.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
