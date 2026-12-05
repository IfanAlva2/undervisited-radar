# Undervisited Radar

An offline program that reads one JSON snapshot of Roblox game records and writes a ranked shortlist of the games most likely to break out — the games under 25,000 total visits predicted to pass 100,000 visits within the following 30 days.

## Approach

A gradient-boosting classifier (30 trees, max 7 leaves, learning rate 0.1) trained on the 12 public practice snapshots, over 20 median-robust features, with three rules on top of the model score:

- **Features**: 15 trajectory/engagement features (recent level, growth, trend, spike, favorites ratio, session length, age, visits, last day, last-week total, nonzero days, new-game flag, third-split medians) + 2 relative-engagement percentiles (best of favorites/session vs platform and vs age cohort, so new games are judged fairly) + 3 slope features (log-linear slope, acceleration, last-day jump). Sustained growth over 14 days predicts continued growth; a one-day spike that fades does not.
- **Why boosting, not logistic regression**: the signal is an interaction — high growth *and* high engagement means breakout, while a high current level that is flat does not. A linear model cannot express that; a boosted tree can.
- **Platform-drift no-breakout detector**: when the platform's 7-day drift (all games and big games) falls below its bars, the answer is an empty list — the only way to pass a week where nothing breaks out.
- **Adaptive pick count**: the number of picks follows the fraction of rising games in the snapshot (viral weeks get 10, others fewer), because the DCG denominator grows with extra picks.

## Results (dev)

- **grade-local: 13/13, 100/100 points** — example 4/4; all 12 practice snapshots at 8/8 (in-sample: the model was trained on these same snapshots).
- Leave-one-snapshot-out out-of-sample (honest estimate): **11/12, mean DCG 0.750** (logistic-regression baseline: 11/12, 0.703).
- No-breakout weeks (p10–p12) return an empty list.
- Runtime ~0.2 s per case (cap 2 s), deterministic (two runs byte-identical), 4,120 bytes compressed.

## Run

`main.ts` (Node 22, standard library only) reads the snapshot from `/input/<id>.in` and writes the ranked list to `/output/<id>.out`.
