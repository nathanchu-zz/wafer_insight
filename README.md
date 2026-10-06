# Wafer Insight

Offline exploratory analysis for wide semiconductor wafer CSVs. Main outcome:
inline inspection `defect_density`; default bad-wafer threshold is **density >= 2.0**.
The source is a readable `.py` file. No LLM, network connection, API key, server,
telemetry, or cloud service is used at runtime. The HTML report embeds its charts
and uses no CDN. The GUI uses Python's standard-library Tkinter.

The workflow is reusable across excursions and accepts varying wafer counts,
lot counts, column counts, and process loops. It is intended for approximately
10–150 lots and 4–15 steps, including sampled inspection. There is no claim that
every input contains enough information for correlations. Sparse data, a constant
target, or no variable eligible predictors produce an **insufficient-data HTML
report**, not a fabricated model result. Invalid schemas/timestamps get actionable
errors. Individual findings lacking support are labeled insufficient even when
the overall dataset supports a model.

For a focused excursion, supply only the relevant steps in the CSV, or set
`include_steps` to a list such as `["4070_5440", "4074_5440", "4070_5450"]`.
The suffix is the literal LPT_OPN pair. Non-step metadata is retained. Raw columns
without step suffixes still need explicit `exclude_columns` or type overrides
when they should not enter modeling. Intervals referencing excluded endpoints
are skipped. Set `validation_lots` to explicit lot IDs to reserve newly collected
confirmation lots; by default the program uses the seeded lot split. Do not
choose holdout lots based on their outcomes.

## Windows 11 quick start

Extract this package to a local folder. Use Python 3.10 or newer (64-bit Python
3.11/3.12 recommended for package availability). From PowerShell in that folder:

```powershell
python .\wafer_insight.py gui
```

If dependencies are absent, first install them using the offline instructions
below. Do not use a mapped cloud/synced output folder if your company requires
the data to stay exclusively on the laptop.

In the GUI:

1. Browse to the CSV and choose an output folder.
2. Click **Profile CSV**. This writes `config.json`, `column_review.csv`, and
   `cleaning_issues.csv` without fitting a model.
3. Review the editable JSON: target/IDs, column types and roles, missing tokens,
   exclusions, time formats, timing intervals, and sequence groups.
4. Save configuration; click **Run analysis**. The GUI saves the current editor
   text before running. Open the generated `report.html` in a browser.

Each completed run needs a new output folder. A profile can share the folder
with its first analysis. Nothing opens automatically or uploads your dataset.
Close the GUI only after the job finishes; closing terminates its background job.
The GUI expects UTF-8 CSV with commas. Use CLI encoding/delimiter options for
other CSV formats. Python builds without Tkinter can use the CLI.

## PowerShell commands

```powershell
# Profile and review column types before fitting:
python .\wafer_insight.py profile --input 'C:\data\wafers.csv' --out '.\profile'

# Edit .\profile\config.json, then run:
python .\wafer_insight.py run --input 'C:\data\wafers.csv' --config '.\profile\config.json' --out '.\analysis_01'

# Threshold override (a new outcome setting means a new exploratory run):
python .\wafer_insight.py run --input 'C:\data\wafers.csv' --config '.\profile\config.json' --out '.\analysis_02' --threshold 2.0

# Older Windows CSV encoding, if needed:
python .\wafer_insight.py profile --input 'C:\data\wafers.csv' --out '.\profile' --encoding cp1252

# Generated synthetic demonstration, not production evidence:
python .\wafer_insight.py demo --out '.\demo'
python .\wafer_insight.py run --input '.\demo\demo.csv' --config '.\demo\demo_config.json' --out '.\demo_results_new'

# Regression tests, no external test framework:
python -m unittest discover -s tests -v
```

## Offline dependencies

If the company Python already has NumPy, pandas, SciPy, scikit-learn, and
Matplotlib in the supported versions in `requirements.txt`, no installation is
needed. Dependencies are third-party libraries, not LLMs.

Otherwise, have IT prepare wheels on an approved connected **Windows computer
with the same Python minor version and CPU architecture** as the company laptop:

```powershell
python -m pip download --only-binary=:all: --dest '.\wheels' -r '.\requirements.txt'
```

Transfer the project and `wheels` folder using your approved process, then on
the offline laptop:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links '.\wheels' -r '.\requirements.txt'
.\.venv\Scripts\python.exe .\wafer_insight.py gui
```

These commands do not require activating a PowerShell script. An optional
`install_offline.ps1` automates the same two installation steps if your script
policy allows it. Do not change corporate execution policy to use this tool.
The package does **not** bundle Windows wheels. Linux/macOS wheels will not work
on Windows. `--no-index` prevents pip from reaching package indexes. Outputs
record the actual installed versions. Tested here on Python 3.12 with NumPy
2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8.

## Input and cleaning

One row per wafer, with last-event logout parameters in wide columns such as
`equipment_4070_5440` or `proc_seq_4074_5440`. Wafer ID defaults to `WaferID`;
target defaults to `defect_density`. Lot defaults to everything before the last
hyphen in the wafer ID (`4-1234567-01` -> `4-1234567`). An explicit lot column or
custom regex can override this. Include `device_id` when available.

CSV values are read as strings first. Column names and values are retained;
column roles/types determine transformations. Known slot and sequence aliases
become numeric, so `001` and `099` become `1` and `99`. Equipment/robot categories
stay categorical. Unknown numeric columns are inferred only when at least 95%
of observed values parse; other ambiguous columns remain categorical or are
flagged for high-cardinality review. This is a heuristic, not semantic knowledge.
Review profile results. New columns are inferred on later runs; old overrides
remain active. Configured columns that disappear cause an error to expose schema
changes instead of silently ignoring them.

Defaults treat blank, X, NaN, NA, N/A, NULL, NONE, and '-' as missing. Per your
stated rule, zero is also missing, including target zero. **If a zero defect
density is a legitimate inspected outcome, set `target_zero_is_missing: false`.**
Per-column zero overrides are available. Zero in identifiers such as `ST0001`
or `CV4000` is not removed. Derived zero queue duration/positions-from-end remain
valid. Missing/invalid/negative targets are excluded, never imputed. Predictor
imputation is fitted inside the model's training fold; missingness can be examined
as its own association, explicitly labeled.

`X` cannot reveal whether a wafer skipped a step or only lacks a log. Add a
separate route/visit indicator if you can distinguish these. Range violations and
unparseable values become missing and are logged by value/count. `value_map`
supports recurring corrections; strict datetime formats avoid ambiguous guesses.

Example column overrides within `columns`:

```json
{
  "boatslot_4074_5440": {
    "type": "numeric", "role": "slot", "minimum": 1, "maximum": 99,
    "value_map": {"NOT RUN": null, "slot 001": "1"}
  },
  "procseq_4074_5440": {"type": "numeric", "role": "sequence"},
  "ET_TOOL_4070_5440": {"type": "categorical", "role": "equipment"},
  "start_time_4070_5450": {
    "type": "datetime", "role": "timestamp", "datetime_format": "%m/%d/%Y %H:%M:%S"
  },
  "pressure_4070_5440": {"type": "numeric", "zero_is_missing": false}
}
```

`procseq`, `proc_seq`, `process_sequence`, and similar compact aliases are
recognized automatically. An unknown module alias can be assigned role
`sequence` manually. Numeric equipment labels must still be categorical.
Do not include future inspections, defect flags derived from the target, downstream
yield, or outcome-triggered disposition as predictors. Set their type to `ignore`
or add them to `exclude_columns`.

## Sorters

Any categorical/ID column containing equipment matching `^ST[digits]...` triggers
sorter exclusion. The **entire LPT/OPN step**, including slots, robots, missingness,
and sequence columns, is excluded. This prevents a sorter ID from re-entering as
a category or missing-data proxy. If the equipment column mixes sorter and other
equipment, that whole step is excluded conservatively. Timing intervals with an
excluded endpoint are skipped and reported. Adjust `sorter_regex` for additional
names and review `cleaning_audit.csv`.

## Process times, queues, and subloops

Define each interval explicitly in `timing_intervals`:

```json
[
  {
    "name": "queue_5440_to_5450_hours",
    "start": "end_time_4070_5440",
    "end": "start_time_4070_5450",
    "unit": "hours"
  },
  {
    "name": "subloop_etch_duration_minutes",
    "start": "etch_start_4100_5500",
    "end": "etch_end_4100_5500",
    "unit": "minutes"
  }
]
```

Both endpoints must be configured as datetime columns. Available units: seconds,
minutes, hours. Use one consistent time zone, ideally export UTC or explicit UTC
offsets. Naive timestamps are assumed UTC for arithmetic; the tool cannot repair
daylight-saving ambiguity in local naive exports. Zero-length intervals are valid;
negative durations are flagged and made missing.

Set `inspection_time_column` to a valid datetime column to mask known
post-inspection step records and interval endpoints. Without it, the program
cannot verify temporal precedence; you must supply only pre-inspection data.
Absolute timestamps are not predictors. Equipment columns without a corresponding
step timestamp still require manual temporal verification.

## Sequence/order and complete versus sampled lots

Raw sequence is included. Additional relative order and positions-from-end
features are computed within each lot (and optional additional groups). Without
actual totals, their names explicitly say `observed_max`. With six inspected
wafers from a 25-wafer lot, maximum observed sequence is not necessarily 25.

You can supply an actual total column and group identity columns:

```json
[
  {
    "sequence": "proc_seq_4074_5440",
    "group_columns": ["boat_id_4074_5440"],
    "total_column": "actual_run_size_4074_5440"
  }
]
```

This belongs under `sequence_groups`. The sequence must have a compatible
one-based numbering convention. For lot order, use actual lot size; for batch
order, use actual batch size. If a batch spans lots, observed-max features still
use a per-lot group; provide actual totals for meaningful batch-tail position.
An observed tail association does not establish a true end-of-run etch effect.

More lots with measured inspection targets can improve evidence across lots even
when each lot has only six inspected wafers. Keep full-inspection lots too. Input
may contain uninspected wafers with blank target values; these do not become good
wafers and are excluded from fitting/report target statistics. Observed sequence
features can use all supplied logout rows, but still do not establish actual
run size unless you supply it. Track sampling separately:

- Include an inspection coverage column such as `inspection_coverage` (`full`
  versus `sampled`) and sampling scheme (`random`, `fixed_slots`, `triggered`).
- Treat coverage and sampling columns as metadata/ignored for process modeling.
- Inspect findings separately for full and sampled cohorts; targeted sampling
  can bias process associations and this tool does not estimate sampling weights.

`inspection_coverage`, `sampling_scheme`, and `lot_size` are detected as metadata
automatically. Other names can be set via `inspection_coverage_column`,
`sampling_scheme_column`, and `lot_size_column`. `sampling_summary.csv` records
inspected wafer numbers/counts for each lot; `feature_coverage.csv` reports actual
observed slot/sequence/timing ranges. `validation_cohort_effects.csv` supplies
descriptive checks for each coverage/sampling group without additional p-values.
Always inspecting VW#01–06 limits full-lot inference. Sorting may give those
wafers broad process-order coverage, but that coverage must be observed rather
than assumed. The uninspected 19 wafers never receive invented target values.

Probe maps are not required. They should not replace the inline defect-density
target. This version does not ingest or analyze spatial maps.

## Last-event behavior

The normal input already contains the last pre-inspection event for each step.
For repeated wafer rows, the program refuses to infer chronological order from
CSV row order:

1. **Complete repeated snapshots:** configure a datetime
   `row_event_time_column`. The latest complete row per wafer is retained. This
   does not merge independent step events from older snapshots.
2. **Separate step event rows:** configure `inspection_time_column` and
   `last_event_steps`. Each group selects its latest event **on or before the
   latest timestamped inspection**. Every changing process column must belong
   to a group. Example:

```json
[
  {
    "timestamp": "logout_time_4070_5440",
    "columns": ["equipment_4070_5440", "boatslot_4070_5440", "procseq_4070_5440"]
  }
]
```

All configured event groups must be disjoint. Invalid timestamps and conflicting
events tied at the same timestamp cause an error. Last-event resolution affects
retained values, not an inference about causal order. A truly long log table
must first be pivoted to the documented wide event format; long-format import
is not included.

## Analysis and interpretation

1. A fixed seeded split holds out approximately 28% of lots (7 of 25) for final
   validation. Every wafer from a lot stays in its partition.
2. Random Forest and Extra Trees regressors model `log(1 + density)` to accommodate
   the target's range. Discovery-only GroupKFold CV selects the regressor by
   log-scale MAE. Imputation/one-hot encoding are fitted inside each training
   fold. Raw IDs and raw dates are excluded. Device is an adjustment predictor.
3. Equipment pairs are enumerated independently of single-tool ranking. A pair
   can therefore surface without either tool showing a large marginal effect.
   Discovery-only numeric cutpoints, categorical contrasts, and shallow tree
   paths propose additional two/three-condition hypotheses, including timing
   and sequence effects. Missingness rules are labeled.
4. Candidates need at least 8 exposed and 8 comparison wafers and 3 lots with
   both groups within matching lot/device strata. They are ranked on discovery
   evidence. Up to 30 distinct exposure masks are locked for validation, with
   at most two rules per source-feature set and representation of each supported
   rule kind so threshold variants of one tool pair do not crowd out timing leads.
5. Validation computes within-lot/device mean log contrasts, averages strata
   within a lot using the smaller group's size, then weights lots equally.
   Bootstrap intervals resample these lot effects. Sign-flip tests operate on
   lot effects; they require symmetry and independent lots. BH q-values adjust
   across all locked findings (unsupported findings count as p=1).
   Standard BH guarantees require dependence assumptions among tests; overlapping
   rules are correlated. The tool reports q-values as exploratory evidence.
6. A fixed Extra Trees classifier also reports threshold discrimination when
   both classes have sufficient training data. Its scores are **uncalibrated**.
   Regression and classification are separate views of the same inline target.
7. Held-out permutation importance shuffles each raw feature within device
   strata. Correlated process variables can mask one another; importance is
   model-specific and descriptive. Raw and lot/device-centered Spearman
   correlations are also exported from discovery data only, without naive
   wafer-level significance claims.

Equipment pairs are **co-exposure associations**. For pair candidates, an
additional descriptive difference-in-differences contrast is supplied when all
four combinations exist within a lot/device. No separate synergy significance
claim is made. With too few cells, synergy is unavailable. This is not proof that
the combination creates defects beyond individual tool effects.

No strong association is an acceptable result. A model that cannot improve on
the device-aware median baseline is flagged. Positive held-out direction with a
large q-value remains exploratory. With seven validation lots, statistical
resolution and power are limited, especially after multiple comparisons.

Changing settings after reading the holdout report consumes its independence.
Use newly collected lots for confirmation; do not repeatedly change the seed
until a desired result appears. Lots sharing runs can remain dependent across
the split. Device/lot adjustment does not remove every recipe, maintenance,
time, route, or measurement confounder. This program is a hypothesis generator,
not a causal engine or production process-control decision system.

Pair enumeration is bounded at 40 equipment columns, 20 supported levels each,
12,000 combinations; shallow paths at 1,500. Limits are configurable and
truncation is announced in the report. Three-plus-equipment searches rely on
shallow tree paths and are not exhaustive. A 100–200-column dataset may take
minutes; increase `n_jobs` only if company laptop resources allow it.

## Outputs

| File | Purpose |
|---|---|
| `report.html` | Self-contained offline charts, model checks, searchable findings |
| `findings.csv` / `findings.json` | Ranked candidates, locked rules, holdout effects, support, p/q, status |
| `finding_wafers.csv` | Exposed wafer IDs for each finding and partition |
| `validation_lot_effects.csv` | Each lot's adjusted effect for each finding |
| `validation_cohort_effects.csv` | Descriptive effects separated by inspection coverage/scheme |
| `sampling_summary.csv` / `feature_coverage.csv` | Observed wafer numbers, inspected counts, feature ranges |
| `wafer_predictions.csv` | Measured outcome, partition, heldout-only prediction and bad score |
| `cleaned_features.csv` | Exact transformed raw/derived candidate predictors |
| `feature_importance.csv` | Heldout model feature sensitivity |
| `numeric_correlations_discovery.csv` | Descriptive numeric screening |
| `cleaning_audit.csv` / `column_review.csv` | Types, roles, missingness, examples, predictor/exclusion status |
| `cleaning_issues.csv` | Unparseable values and invalid intervals |
| `cv_folds.csv` | Discovery fold metrics and lot membership |
| `used_config.json` / `summary.json` | Settings, lot split, search limits, versions, input hash |

Model objects are not serialized. Each run is reproducible from input/config
and recorded dependency versions; no unsafe pickles need to be loaded. CSV
string cells starting with formula characters receive a protective apostrophe.
Wafer IDs beginning `4-...` are unchanged. Exact machine-readable rule values
remain in JSON.

## Method references

Primary implementation references (documentation may evolve):

- scikit-learn GroupKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- scikit-learn common pitfalls / leakage: https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html
- Correlated-feature importance example: https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html

## Scope and remaining verification

Tested on synthetic wide wafer data, including a planted equipment-pair effect,
queue/order signal, misleading ST sorter, placeholders, type overrides,
last-event resolution, and missing inspection targets. A real column profile
must still be reviewed with a process engineer. Native Windows GUI behavior
and the company's Python environment have not been exercised in this build
environment. No production dataset was available while developing this version.
