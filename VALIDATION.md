# Build validation

This is a synthetic-data validation record, not semiconductor production evidence.

- 23 automated regression tests passed using `python -m unittest discover -s tests -v`.
- Full default 350-wafer / 25-lot demonstration completed and found the planted
  ET1002 + CV2002 equipment co-exposure association. ST sorter columns and all
  parameters at the sorter step were excluded. The final report uses 7 heldout
  lots; all discovery/validation lot sets are disjoint.
- A 10-lot / 60-wafer fixed-sampling case completed with explicit confirmation
  lots. With only 3 validation lots, it did not claim q <= 0.05 evidence.
- A 150-lot / 900-wafer / 201-input-column / 15-step scale check completed and
  found a planted equipment combination. For this smoke check, settings were
  reduced to 12 trees, 1 permutation repeat, 100 bootstrap repeats, and 8 locked
  findings. This does not benchmark the default settings or a company laptop.
- A 201-column cleaning/feature-build check passed with pandas fragmentation
  warnings treated as errors after optimizing wide-frame construction.
- Generated chart readability was visually checked. HTML contains embedded PNGs
  and no remote script or image resources.

Tests cover slot conversion and alias recognition, categorical equipment
preservation, value/range overrides, new columns, missing targets, target zero
overrides, sorter proxy removal, sampling metadata, actual sequence totals,
negative/future intervals, strict date formats, duplicate/event timestamp
handling, per-step last pre-inspection event selection, within-lot/device
adjustment, equal lot weighting, exact sign-flip resolution, multiple-testing
adjustment, a pure equipment interaction with no marginal tool effect,
training-only imputation, unknown test categories, loop scopes, explicit
validation lots, and insufficient-data reporting.

Environment: Linux; Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0,
scikit-learn 1.8.0, Matplotlib 3.10.8. Native Windows 11/Tkinter and corporate
Python configurations have not been tested here. No company dataset was supplied.
