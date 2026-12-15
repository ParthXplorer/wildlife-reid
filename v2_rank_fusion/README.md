# v2 — Rank fusion · public MAP@5 0.88401

**Idea:** v1's first guess is usually right, so leave it alone. Improve ranks 2–5 by letting the earlier models, neighbouring query photos and gallery abundance vote on the alternatives.

A direct replacement for v1 was tried first: a consensus model that blended a nonlinear kernel metric with peer messages. It scored **0.87923** publicly, worse than v1. v2 therefore keeps that model only as an extra *vote*, and makes two hard guarantees:

1. v1's **first prediction never changes**;
2. the position of `new_individual` in the list **never changes**.

## The scoring rule

Each named animal gets a positional vote from each ranking (1.00, 0.60, 0.39, 0.27, 0.19 for named ranks 1–5).

```
score = (v1 vote + 0.12·B + 1.4·P) × exp(0.35·A)
```

- **B — backup vote:** 0.20 × unadjusted SIFT retrieval + 0.20 × support-adjusted retrieval + 0.60 × consensus model.
- **P — peer vote:** evidence from other query photos linked to this one with edge probability **≥ 0.95 in both directions**. The weaker edge is raised to the 5th power, and dividing by total donor weight + 0.55 limits long bursts of near-identical frames.
- **A — abundance:** log ratio of how many other queries vote for an animal versus how many its gallery support (count^0.55) would predict, with +1.8 smoothing and clipping to ±1.4. An animal that keeps reappearing across the unlabelled batch gains a little evidence.

`rank_rules.py` also defines the alternatives that lost: top-2/3/4 swaps, a "both models say new" rule, plain fusion, abundance only, and peer only, each with and without locking the first guess.

## Results

| Paired evaluation | Queries | v1 | v2 | Change |
|---|---:|---:|---:|---:|
| Deduplicated historical pool | 2,680 | 0.74062 | 0.74153 | +0.00091 (44 better, 32 worse) |
| Additional mixed gallery | 1,218 | 0.90542 | 0.90500 | −0.00042 |
| Public leaderboard | — | 0.88331 | 0.88401 | **+0.00070** |

The gain is small by design. With the first guess locked, v2 can only move a correct answer between ranks 2–5, which is worth at most 1/2 − 1/5 = 0.3 per query. The cost is that any wrong first guess from v1 stays wrong, and that limitation is what v3 addresses.

## Files

| File | Role |
|---|---|
| `kernel_witness.py` | Nonlinear gallery kernel metric, local ridge reconstruction and collaborative neighbour evidence |
| `robust_choice.py` | Consensus model (kernel + peer messages), selection on one panel and a single frozen audit; `anchor_incumbent` keeps the submitted v1 order when rescoring |
| `rank_rules.py` | Positional ballots, peer and abundance votes, and every rank-aggregation rule that was compared |
| `robustness_splits.py` | Selection / ordinary / shifted / untouched panels built to compare against v1 |
| `fresh_confirmation.py` | The extra 1,218-query panel created after v2's settings were frozen |

The consensus settings are in [`settings/robust_selection.json`](../settings/robust_selection.json). The scored file is [`submissions/v2_submission.csv`](../submissions/v2_submission.csv).
