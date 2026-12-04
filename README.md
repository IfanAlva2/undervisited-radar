# Undervisited Radar

An offline program that reads one JSON snapshot of Roblox game records and writes a ranked shortlist of the games most likely to break out — the games under 25,000 total visits predicted to pass 100,000 visits within the following 30 days.

## Approach

A logistic-regression forecaster (17 median-robust features) trained on the 12 public practice snapshots, with three rules on top of the model score:

- **Relative engagement**: each game's favorites ratio and session length scored as percentiles against its age cohort and the platform median, so new games are judged fairly.
- **Platform-drift no-breakout detector**: when the platform's 7-day drift (all games and big games) falls below its bars, the answer is an empty list — the only way to pass a week where nothing breaks out.
- **Adaptive pick count**: the number of picks follows the fraction of rising games in the snapshot (viral weeks get 10, others fewer), because the DCG denominator grows with extra picks.

## Results (dev, grade-local)

- **10/13 examples passed, 76/100 points** — example 4/4; practice snapshots p03–p05 and p07–p12 at 8/8.
- Leave-one-snapshot-out out-of-sample: **10/12, mean DCG 0.685**.
- Runtime 168–196 ms per case (cap 2 s), deterministic (two runs byte-identical), 2,600 bytes compressed.

## Run

`main.ts` (Node 22, standard library only) reads the snapshot from `/input/<id>.in` and writes the ranked list to `/output/<id>.out`.
