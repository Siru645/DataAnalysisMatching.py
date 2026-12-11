# Data Analysis for the School-Matching Experiment

Python scripts that analyze data from a laboratory experiment on school-matching mechanisms with incomplete preferences, plus simulations that check whether truthful reporting is strategically optimal. The experiment software is in [MatchingProject](https://github.com/Siru645/MatchingProject).

**Data are not included.** The scripts read a combined experiment file (`combined.csv`) that is not distributed because it comes from human-subjects research.

## What's here

| Script | Purpose |
|---|---|
| `20250911Analysis_truthful_report - Copy.py` | Builds truthful-reporting measures and compares rates by treatment, for all subjects and by preference type (complete, incomplete, other) |
| `20250911Analysis_weak_truthful_report - Copy.py` | Same analysis using a weaker definition of truthful reporting that also counts certain exception cases |
| `20250911Analysis_effciency - Copy.py` | Whether each assignment is non-dominated (efficiency) and exchange-free, by mechanism and condition, round by round |
| `20250911Analysis_stability - Copy.py` | Blocking pairs in each assignment (stability), by mechanism and condition, round by round |
| `20250911Analysis_regression - Copy.py` | Earnings by group and statistical tests; writes an updated dataset for regressions |
| `Strategyproof_DA.py` | Simulates Deferred Acceptance over a set of preference profiles and checks whether truthful reporting is weakly dominant |
| `Strategyproof_TTC.py` | Same for Top Trading Cycles |

Each analysis script computes proportions with 95% confidence intervals, tests differences across treatments, and saves subject-level and round-by-round tables and plots.

## Running it

Requires Python 3.9+ with pandas, numpy, scipy, and matplotlib.

```bash
pip install pandas numpy scipy matplotlib
```

1. Place your combined data file next to the scripts, or edit the path on line 7 of each analysis script to point at it.
2. Run the scripts in any order. Each reads `combined.csv` and writes its own output files.

The two `Strategyproof_*.py` scripts need no data. They use preference profiles defined in the file.

## Notes

- Logistic regressions reported in the paper are not in this repository.
