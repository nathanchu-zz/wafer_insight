#!/usr/bin/env python3
"""Wafer Insight: offline, lot-aware exploratory inline-defect analysis.

No network, API, telemetry, LLM, or cloud runtime. See README.md for assumptions.
Python 3.10+. Commands: profile, run, gui, demo. Author: OpenAI Codex.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import itertools
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

VERSION = "1.0.0"
MISSING = "__MISSING__"
DEFAULTS = {
    "wafer_column": "WaferID", "target_column": "defect_density",
    "lot_column": None, "lot_regex": r"^(?P<lot>.+)-(?P<wafer>\d+)$",
    "device_column": None, "inspection_time_column": None,
    "inspection_coverage_column": None, "sampling_scheme_column": None,
    "lot_size_column": None,
    "row_event_time_column": None,
    "threshold": 2.0, "missing_tokens": ["", "X", "NAN", "NA", "N/A", "NULL", "NONE", "-"],
    "zero_is_missing": True, "target_zero_is_missing": True,
    "sorter_regex": r"(?i)^ST\d+[A-Z0-9_-]*$",
    "columns": {}, "timing_intervals": [], "sequence_groups": [],
    "last_event_steps": [], "exclude_columns": [],
    "include_steps": None, "validation_lots": None,
    "holdout_fraction": 0.28, "seed": 4070,
    "cv_folds": 5, "n_trees": 160, "n_jobs": 2,
    "min_rule_wafers": 8, "min_rule_lots": 3,
    "max_pair_features": 40, "max_equipment_levels": 20,
    "max_pair_candidates": 12000, "max_tree_candidates": 1500,
    "max_rule_depth": 3, "max_findings": 30,
    "permutation_repeats": 3, "bootstrap_repeats": 1500,
}


def log(message):
    print(message, flush=True)


def compact(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def step_of(column):
    m = re.search(r"_(\d+)_(\d+)$", column)
    return "_".join(m.groups()) if m else None


def load_csv(path, encoding="utf-8-sig", delimiter=","):
    # Read strings first: pandas must not turn equipment identifiers into numbers.
    with Path(path).open(encoding=encoding, newline="") as handle:
        header = next(csv.reader(handle, delimiter=delimiter))
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV headers. Rename them before analysis.")
    if any(not c.strip() or c != c.strip() for c in header):
        raise ValueError("Headers must be nonempty and have no outer whitespace.")
    if any(c.startswith("__") for c in header):
        raise ValueError("Column names starting with '__' are reserved.")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=encoding,
                       sep=delimiter).reset_index(drop=True)


def numeric_values(series):
    # No ambiguous thousands/decimal guessing. Override using a value_map.
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def infer_column(column, series, config):
    key = compact(re.sub(r"_\d+_\d+$", "", column))
    result = {"type": "categorical", "role": "parameter"}
    if column == config["wafer_column"] or column == config.get("lot_column"):
        return {"type": "id", "role": "identity"}
    if column == config["target_column"]:
        return {"type": "numeric", "role": "target"}
    if column == config.get("device_column"):
        return {"type": "categorical", "role": "device"}
    if column in [config.get("inspection_coverage_column"), config.get("sampling_scheme_column")]:
        return {"type": "id", "role": "sampling_metadata"}
    if column == config.get("lot_size_column"):
        return {"type": "numeric", "role": "lot_size_metadata", "include": False}
    if any(x in key for x in ["equipment", "equipid", "eqpid", "toolid"]) or key in ["tool", "equip", "eqp"]:
        return {"type": "categorical", "role": "equipment"}
    if key in ["procseq", "processseq", "processsequence", "processingsequence", "lotsequence"]:
        return {"type": "numeric", "role": "sequence"}
    if "slot" in key:
        return {"type": "numeric", "role": "slot"}
    if any(x in key for x in ["timestamp", "starttime", "endtime", "logouttime", "datetime"]) or key in ["start", "end", "logout", "inspectiontime"]:
        return {"type": "datetime", "role": "timestamp", "datetime_format": "ISO8601"}
    if key in ["runid", "batchid", "lotid", "foupid", "carrierid", "boatid"] or key.endswith("id"):
        return {"type": "id", "role": "group_identifier"}
    vals = series.astype(str).str.strip()
    vals = vals[~vals.str.upper().isin([str(v).upper() for v in config["missing_tokens"]])]
    if len(vals) and numeric_values(vals).notna().mean() >= 0.95:
        result["type"] = "numeric"
    elif vals.nunique() > max(30, 0.6 * len(vals)):
        result = {"type": "id", "role": "high_cardinality_review"}
    return result


def infer_config(raw):
    cfg = json.loads(json.dumps(DEFAULTS))
    names = {compact(c): c for c in raw.columns}
    cfg["wafer_column"] = names.get("waferid", cfg["wafer_column"])
    cfg["target_column"] = names.get("defectdensity", cfg["target_column"])
    cfg["device_column"] = names.get("deviceid") or names.get("device")
    cfg["lot_column"] = names.get("lotid") or names.get("lotnumber")
    cfg["inspection_time_column"] = names.get("inspectiontime") or names.get("inspectiontimestamp")
    cfg["inspection_coverage_column"] = names.get("inspectioncoverage")
    cfg["sampling_scheme_column"] = names.get("samplingscheme")
    cfg["lot_size_column"] = names.get("lotsize")
    cfg["columns"] = {c: infer_column(c, raw[c], cfg) for c in raw.columns}
    return cfg


def read_config(path, raw):
    cfg = infer_config(raw)
    if path:
        supplied = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        # Column definitions merge, including newly encountered columns.
        overrides = supplied.pop("columns", {})
        cfg.update(supplied)
        cfg["columns"] = {c: infer_column(c, raw[c], cfg) for c in raw.columns}
        for c, spec in overrides.items():
            if c not in raw:
                raise ValueError(f"Configured column not found: {c}. Profile the current CSV.")
            cfg["columns"][c].update(spec)
    for c in [cfg["wafer_column"], cfg["target_column"]]:
        if c not in raw:
            raise ValueError(f"Required column not found: {c}; edit configuration.")
    for key in ["lot_column", "device_column", "inspection_time_column", "row_event_time_column",
                "inspection_coverage_column", "sampling_scheme_column", "lot_size_column"]:
        if cfg.get(key) and cfg[key] not in raw:
            raise ValueError(f"Configured {key} not found: {cfg[key]}")
    if cfg["columns"][cfg["target_column"]]["type"] != "numeric":
        raise ValueError("Target column must have type numeric.")
    if cfg["columns"][cfg["wafer_column"]]["type"] != "id":
        raise ValueError("Wafer column must have type id to preserve identifiers.")
    if not math.isfinite(float(cfg["threshold"])) or cfg["threshold"] < 0:
        raise ValueError("threshold must be a finite nonnegative number.")
    if not 0.15 <= cfg["holdout_fraction"] <= 0.5:
        raise ValueError("holdout_fraction must be between 0.15 and 0.5.")
    for key in ["cv_folds", "n_trees", "min_rule_wafers", "min_rule_lots",
                "max_pair_features", "max_equipment_levels", "max_pair_candidates",
                "max_tree_candidates", "max_rule_depth", "max_findings",
                "permutation_repeats", "bootstrap_repeats"]:
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if cfg["cv_folds"] < 2 or cfg["min_rule_lots"] < 2:
        raise ValueError("cv_folds and min_rule_lots must be at least 2.")
    for c in cfg["exclude_columns"]:
        if c not in raw:
            raise ValueError(f"Excluded column not found: {c}")
    return cfg


def parse_dates(series, spec):
    return pd.to_datetime(series, errors="coerce", utc=True,
                          format=spec.get("datetime_format", "ISO8601"))


def clean(raw, cfg):
    cleaned = {}
    issues, audit = [], []
    for c in raw.columns:
        spec = cfg["columns"][c]
        kind = spec["type"]
        if kind not in ["numeric", "categorical", "datetime", "id", "ignore"]:
            raise ValueError(f"Unknown type '{kind}' for {c}")
        s = raw[c].astype(str).str.strip()
        mapping = spec.get("value_map", {})
        mapped = s.map(lambda v: str(mapping.get(v, v)) if mapping.get(v, v) is not None else "")
        tokens = {str(v).upper() for v in cfg["missing_tokens"] + spec.get("missing_tokens", [])}
        empty = mapped.str.upper().isin(tokens)
        x = mapped.mask(empty)
        invalid = pd.Series(False, index=s.index)
        if kind == "numeric":
            result = numeric_values(x)
            invalid = x.notna() & result.isna()
            zero_missing = spec.get("zero_is_missing", cfg["target_zero_is_missing"]
                                    if c == cfg["target_column"] else cfg["zero_is_missing"])
            if zero_missing:
                result = result.mask(result == 0)
            out_range = pd.Series(False, index=s.index)
            if "minimum" in spec:
                out_range |= result < spec["minimum"]
            if "maximum" in spec:
                out_range |= result > spec["maximum"]
            invalid |= out_range
            result = result.mask(out_range)
        elif kind == "datetime":
            result = parse_dates(x, spec)
            invalid = x.notna() & result.isna()
        else:
            result = x.astype(object).where(x.notna(), np.nan)
            if spec.get("uppercase", False):
                result = result.str.upper()
            if spec.get("zero_is_missing", cfg["zero_is_missing"]):
                result = result.mask(numeric_values(x) == 0)
        for value, count in s[invalid].value_counts().items():
            issues.append({"column": c, "value": value, "count": int(count),
                           "reason": "unparseable_or_out_of_range", "action": "converted_to_missing"})
        cleaned[c] = result
        audit.append({"column": c, "type": kind, "role": spec.get("role", "parameter"),
                      "step": step_of(c) or "", "missing_before": int(empty.sum()),
                      "missing_after": int(result.isna().sum()),
                      "invalid_values": int(invalid.sum()), "unique_nonmissing": int(result.nunique()),
                      "mapped_values": int((mapped != s).sum()),
                      "examples": " | ".join(s.unique()[:8]), "status": "available"})
    return pd.DataFrame(cleaned, index=raw.index), audit, issues


def resolve_last_events(data, cfg, notes):
    wafer = cfg["wafer_column"]
    if data[wafer].isna().any():
        raise ValueError("Missing WaferID. Fix IDs before analysis.")
    if not data[wafer].duplicated().any():
        return data.copy().reset_index(drop=True)
    steps = cfg.get("last_event_steps", [])
    row_time = cfg.get("row_event_time_column")
    if not steps:
        if not row_time:
            raise ValueError("Repeated WaferID: configure row_event_time_column for complete snapshots, "
                             "or last_event_steps plus inspection_time_column for separate step records. "
                             "CSV row order is not a reliable last-event timestamp.")
        if row_time not in data or cfg["columns"][row_time]["type"] != "datetime":
            raise ValueError("row_event_time_column must be an existing datetime column.")
        if data[row_time].isna().any():
            raise ValueError("Duplicate snapshots need valid row_event_time_column on every row.")
        check_time_ties(data, wafer, row_time)
        out = data.sort_values(row_time, kind="stable").drop_duplicates(wafer, keep="last")
        notes.append(f"Kept last complete snapshot per wafer using {row_time}; {len(data)-len(out)} older rows removed.")
        return out.reset_index(drop=True)
    inspection = cfg.get("inspection_time_column")
    if not inspection or inspection not in data or cfg["columns"][inspection]["type"] != "datetime":
        raise ValueError("Separate event rows require a datetime inspection_time_column.")
    target = cfg["target_column"]
    records = []
    step_columns = set()
    for entry in steps:
        for c in [entry["timestamp"]] + entry["columns"]:
            if c not in data:
                raise ValueError(f"last_event_steps references missing column {c}")
        if cfg["columns"][entry["timestamp"]]["type"] != "datetime":
            raise ValueError("last_event_steps timestamps must have type datetime.")
        cols = set(entry["columns"]) | {entry["timestamp"]}
        if cols & step_columns or wafer in cols or target in cols or inspection in cols:
            raise ValueError("last_event_steps column sets must be disjoint and exclude outcome/identity.")
        step_columns |= cols
    for _, group in data.groupby(wafer, sort=False):
        outcomes = group[group[target].notna()]
        if outcomes.empty or outcomes[inspection].isna().any():
            raise ValueError("Each duplicate wafer needs a timestamped inspection outcome.")
        metadata = [c for c in [wafer, target, inspection, cfg.get("lot_column"), cfg.get("device_column")] if c]
        check_time_ties(outcomes[metadata], wafer, inspection)
        row = outcomes.sort_values(inspection, kind="stable").iloc[-1].copy()
        cutoff = row[inspection]
        for entry in steps:
            t = entry["timestamp"]
            active = group[entry["columns"]].notna().any(axis=1)
            if (active & group[t].isna()).any():
                raise ValueError(f"Event with missing timestamp in {t}.")
            events = group[group[t].notna() & (group[t] <= cutoff)]
            if events.empty:
                row[list(set(entry["columns"]) | {t})] = np.nan
                continue
            check_time_ties(events[list(set(entry["columns"]) | {wafer, t})], wafer, t)
            last = events.sort_values(t, kind="stable").iloc[-1]
            for c in set(entry["columns"]) | {t}:
                row[c] = last[c]
        # Other changing process columns must be explicitly mapped to a step.
        metadata = {wafer, target, inspection, cfg.get("lot_column"), cfg.get("device_column")}
        for c in data.columns:
            if c not in step_columns | metadata and group[c].nunique(dropna=True) > 1:
                raise ValueError(f"Duplicate wafer has changing unmapped column {c}; add it to last_event_steps.")
        records.append(row)
    notes.append(f"Resolved {len(data)-len(records)} duplicate rows using last pre-inspection event per configured step.")
    return pd.DataFrame(records).reset_index(drop=True)


def check_time_ties(data, wafer, timestamp):
    tied = data.duplicated([wafer, timestamp], keep=False)
    for _, group in data[tied].groupby([wafer, timestamp], dropna=False):
        if len(group.drop_duplicates()) > 1:
            raise ValueError(f"Conflicting events have identical {timestamp}; resolve timestamp ties explicitly.")


def build_features(data, cfg, audit, issues, notes):
    wafer, target = cfg["wafer_column"], cfg["target_column"]
    lots = data[cfg["lot_column"]] if cfg.get("lot_column") else data[wafer].str.extract(cfg["lot_regex"])["lot"]
    if lots.isna().any():
        raise ValueError("Lot extraction failed. Supply lot_column or correct lot_regex.")
    meta = pd.DataFrame({"wafer": data[wafer], "lot": lots.astype(str)})
    dev = cfg.get("device_column")
    meta["device"] = data[dev].fillna(MISSING).astype(str) if dev else "ALL"
    for key, label in [("inspection_coverage_column", "inspection_coverage"), ("sampling_scheme_column", "sampling_scheme")]:
        meta[label] = data[cfg[key]].fillna("UNKNOWN").astype(str) if cfg.get(key) else "UNKNOWN"
    extracted = data[wafer].str.extract(cfg["lot_regex"])
    meta["wafer_number"] = extracted["wafer"].fillna("UNKNOWN").astype(str) if "wafer" in extracted else "UNKNOWN"
    size_column = cfg.get("lot_size_column")
    meta["actual_lot_size"] = data[size_column] if size_column else np.nan
    if dev and data[dev].isna().any():
        notes.append("Some device IDs are missing; those wafers form a separate adjustment stratum.")
    inspection = cfg.get("inspection_time_column")
    if inspection:
        if inspection not in data or cfg["columns"][inspection]["type"] != "datetime":
            raise ValueError("inspection_time_column must have type datetime.")
        if data[inspection].isna().any():
            raise ValueError("Configured inspection timestamps must be valid on every retained wafer.")
    sorter_columns, sorter_steps = set(), set()
    for c in data:
        spec = cfg["columns"][c]
        # Also catch ST values in aliased categorical/id equipment columns.
        if spec["type"] in ["categorical", "id"] and data[c].astype(str).str.match(cfg["sorter_regex"]).any():
            sorter_columns.add(c)
            if step_of(c):
                sorter_steps.add(step_of(c))
    excluded = set(cfg["exclude_columns"]) | sorter_columns
    excluded |= {c for c in data if step_of(c) in sorter_steps}
    if cfg.get("include_steps") is not None:
        steps = {str(s) for s in cfg["include_steps"]}
        excluded |= {c for c in data if step_of(c) and step_of(c) not in steps}
        notes.append("Analysis step scope: " + ", ".join(sorted(steps)) + ". Metadata and explicitly defined in-scope intervals remain available.")
    if sorter_columns:
        notes.append("Sorter exclusion: entire steps containing ST equipment are excluded, including their parameters; "
                     "no sorter category or sorter-missingness feature enters the models.")
    frame, roles = {}, {}
    # Remove known future step values before deriving observed sequence features.
    if inspection:
        for step in {step_of(c) for c in data if step_of(c)}:
            dates = [c for c in data if step_of(c) == step and cfg["columns"][c]["type"] == "datetime"]
            bad = pd.Series(False, index=data.index)
            for c in dates:
                bad |= data[c] > data[inspection]
            if bad.any():
                cols = [c for c in data if step_of(c) == step]
                data = data.copy()
                data.loc[bad, cols] = np.nan
                notes.append(f"Masked {int(bad.sum())} post-inspection step records at {step} before feature derivation.")
    status = {}
    for c in data:
        spec = cfg["columns"][c]
        if c in excluded:
            status[c] = "excluded_sorter_step" if c in sorter_columns or step_of(c) in sorter_steps else "excluded_by_config"
            continue
        if c in [wafer, target, cfg.get("lot_column"), inspection, cfg.get("row_event_time_column"),
                 cfg.get("inspection_coverage_column"), cfg.get("sampling_scheme_column"), size_column]:
            status[c] = "metadata_or_target"
            continue
        if spec["type"] not in ["numeric", "categorical"] or spec.get("include", True) is False:
            status[c] = "not_a_predictor"
            continue
        if data[c].nunique(dropna=True) < 2:
            status[c] = "constant_or_empty"
            continue
        if spec["type"] == "categorical" and data[c].nunique() > 80:
            status[c] = "high_cardinality_excluded"
            notes.append(f"Excluded high-cardinality category {c}; explicitly recode it if meaningful.")
            continue
        frame[c], roles[c] = data[c], spec.get("role", "parameter")
        status[c] = "predictor"
    # Use explicit endpoints; never assume column order is physical process order.
    for interval in cfg["timing_intervals"]:
        name, start, end = interval["name"], interval["start"], interval["end"]
        if name in frame or name in data:
            raise ValueError(f"Derived name collides with column: {name}")
        if start not in data or end not in data:
            raise ValueError(f"Timing endpoints not found for {name}")
        if start in excluded or end in excluded:
            notes.append(f"Skipped interval {name}: endpoint belongs to an excluded step.")
            continue
        if any(cfg["columns"][c]["type"] != "datetime" for c in [start, end]):
            raise ValueError(f"Timing endpoints for {name} must have type datetime.")
        unit = interval.get("unit", "hours")
        scale = {"seconds": 1, "minutes": 60, "hours": 3600}.get(unit)
        if scale is None:
            raise ValueError("Timing unit must be seconds, minutes, or hours.")
        duration = (data[end] - data[start]).dt.total_seconds() / scale
        bad = duration < 0
        if inspection:
            bad |= (data[start] > data[inspection]) | (data[end] > data[inspection])
        issues.append({"column": name, "value": "", "count": int(bad.sum()),
                       "reason": "negative_or_post_inspection_interval", "action": "converted_to_missing"})
        frame[name], roles[name] = duration.mask(bad), "timing"
    # Relative order within observed sample; an explicit actual total is preferred.
    groups = {g["sequence"]: g for g in cfg["sequence_groups"]}
    for c in list(frame):
        if roles[c] != "sequence":
            continue
        entry = groups.get(c, {})
        group_cols = entry.get("group_columns", [])
        if any(g not in data for g in group_cols):
            raise ValueError(f"Sequence grouping column missing for {c}")
        if any(g in excluded for g in group_cols) or entry.get("total_column") in excluded:
            notes.append(f"Skipped relative sequence for {c}: grouping or total column belongs to an excluded step.")
            continue
        key = pd.DataFrame({"lot": meta["lot"]})
        for g in group_cols:
            key[g] = data[g].fillna(MISSING)
        seq = frame[c]
        if (seq.dropna() < 1).any():
            notes.append(f"Sequence {c} contains values below 1; review its numbering convention.")
        total_col = entry.get("total_column")
        if total_col:
            if total_col not in data or cfg["columns"][total_col]["type"] != "numeric":
                raise ValueError(f"total_column for {c} must be an existing numeric column.")
            total = data[total_col].where(data[total_col] > 0)
            total = total.where(seq <= total)
            label = "actual_total"
        else:
            total = seq.groupby([key[k] for k in key], dropna=False).transform("max")
            label = "observed_max"
        frame[f"{c}__position_fraction_{label}"] = seq / total
        frame[f"{c}__positions_from_end_{label}"] = total - seq
        roles[f"{c}__position_fraction_{label}"] = "sequence"
        roles[f"{c}__positions_from_end_{label}"] = "sequence"
    if any("observed_max" in c for c in frame):
        notes.append("Relative sequence uses the maximum among supplied inspected wafers when actual totals are absent. "
                     "It is not proof of the true end of a complete lot/run.")
    for row in audit:
        row["status"] = status.get(row["column"], "not_a_predictor")
    if not inspection:
        notes.append("No inspection timestamp configured. You must verify all supplied predictors precede inspection.")
    # Build wide frames in one allocation; hundreds of inserts fragment pandas blocks.
    frame = pd.DataFrame(frame, index=data.index)
    # Derived columns must also have usable variability.
    frame = frame.loc[:, frame.nunique(dropna=True) >= 2]
    numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
    for c in set(frame) - set(numeric):
        frame[c] = frame[c].astype(object).where(frame[c].notna(), np.nan)
    y = data[target].astype(float)
    valid = y.notna() & np.isfinite(y) & (y >= 0)
    if not valid.all():
        notes.append(f"Excluded {int((~valid).sum())} wafers with missing/invalid target; targets are never imputed.")
    return frame[valid].reset_index(drop=True), y[valid].reset_index(drop=True), meta[valid].reset_index(drop=True), roles


def make_preprocessor(frame):
    nums = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
    cats = [c for c in frame if c not in nums]
    parts = []
    if nums:
        parts.append(("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), nums))
    if cats:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING, keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cats))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


def make_model(frame, cfg, kind="extra", classification=False):
    params = dict(n_estimators=cfg["n_trees"], max_depth=6,
                  min_samples_leaf=max(3, cfg["min_rule_wafers"] // 2),
                  max_features=0.8, random_state=cfg["seed"], n_jobs=cfg["n_jobs"])
    if classification:
        model = ExtraTreesClassifier(**params, class_weight="balanced")
    elif kind == "forest":
        model = RandomForestRegressor(**params)
    else:
        model = ExtraTreesRegressor(**params)
    return Pipeline([("prep", make_preprocessor(frame)), ("model", model)])


def predict_density(model, X):
    return np.maximum(0, np.expm1(model.predict(X)))


def scores(y, prediction, baseline):
    return {"mae_density": float(mean_absolute_error(y, prediction)),
            "r2_density": float(r2_score(y, prediction)) if len(y) > 1 else None,
            "mae_log1p": float(mean_absolute_error(np.log1p(y), np.log1p(prediction))),
            "baseline_mae_density": float(mean_absolute_error(y, baseline)),
            "baseline_mae_log1p": float(mean_absolute_error(np.log1p(y), np.log1p(baseline)))}


def baseline_predictions(ytrain, metatrain, metatest):
    overall = float(np.median(ytrain))
    table = pd.DataFrame({"y": ytrain.to_numpy(), "device": metatrain.device.to_numpy()})
    bydevice = table.groupby("device").y.median().to_dict()
    return metatest.device.map(bydevice).fillna(overall).to_numpy()


def select_models(X, y, meta, train, cfg, notes):
    cv = GroupKFold(n_splits=min(cfg["cv_folds"], meta.iloc[train].lot.nunique()))
    all_metrics, fold_rows = [], []
    for kind in ["extra", "forest"]:
        predictions, bases = np.full(len(train), np.nan), np.full(len(train), np.nan)
        for fold, (a, b) in enumerate(cv.split(X.iloc[train], y.iloc[train], meta.iloc[train].lot), 1):
            tr, te = train[a], train[b]
            assert set(meta.iloc[tr].lot).isdisjoint(meta.iloc[te].lot)
            m = make_model(X.iloc[tr], cfg, kind)
            m.fit(X.iloc[tr], np.log1p(y.iloc[tr]))
            predictions[b] = predict_density(m, X.iloc[te])
            bases[b] = baseline_predictions(y.iloc[tr], meta.iloc[tr], meta.iloc[te])
            fold_rows.append({"model": kind, "fold": fold,
                              "training_lots": " | ".join(sorted(set(meta.iloc[tr].lot))),
                              "validation_lots": " | ".join(sorted(set(meta.iloc[te].lot))),
                              **scores(y.iloc[te], predictions[b], bases[b])})
        result = {"model": kind, **scores(y.iloc[train], predictions, bases)}
        all_metrics.append(result)
        log(f"  {kind}: grouped-CV log MAE {result['mae_log1p']:.4f}")
    best = min(all_metrics, key=lambda r: r["mae_log1p"])["model"]
    model = make_model(X.iloc[train], cfg, best)
    model.fit(X.iloc[train], np.log1p(y.iloc[train]))
    notes.append(f"Selected {best} by discovery-lot grouped CV log-scale MAE; final validation lots were not used for selection.")
    return model, all_metrics, fold_rows


def permutation_importance(model, X, y, meta, cfg):
    # Permute within device strata on validation data; no refitting on validation.
    base = mean_absolute_error(np.log1p(y), model.predict(X))
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for c in X:
        changes = []
        for _ in range(cfg["permutation_repeats"]):
            perturbed = X.copy()
            for _, indices in meta.groupby("device", sort=False).groups.items():
                indices = list(indices)
                perturbed.loc[indices, c] = rng.permutation(X.loc[indices, c].to_numpy())
            changes.append(mean_absolute_error(np.log1p(y), model.predict(perturbed)) - base)
        rows.append({"feature": c, "heldout_log_mae_increase": float(np.mean(changes)),
                     "shuffle_sd": float(np.std(changes)), "repeats": len(changes)})
    return pd.DataFrame(rows).sort_values("heldout_log_mae_increase", ascending=False)


def term_mask(frame, term):
    c, op = term["feature"], term["op"]
    s = frame[c]
    if op == "missing":
        return s.isna().to_numpy()
    if op == "observed":
        return s.notna().to_numpy()
    v = term["value"]
    if op == "eq":
        return (s == v).fillna(False).to_numpy()
    if op == "ne":
        return ((s != v) & s.notna()).to_numpy()
    if op == "le":
        return ((s <= v) & s.notna()).to_numpy()
    if op == "gt":
        return ((s > v) & s.notna()).to_numpy()
    raise ValueError(f"Unknown rule operator: {op}")


def rule_masks(frame, terms):
    exposed, observed = np.ones(len(frame), bool), np.ones(len(frame), bool)
    for term in terms:
        exposed &= term_mask(frame, term)
        if term["op"] not in ["missing", "observed"]:
            observed &= frame[term["feature"]].notna().to_numpy()
    return exposed, observed


def rule_text(terms):
    parts = []
    for t in terms:
        if t["op"] in ["missing", "observed"]:
            parts.append(f"{t['feature']} is {t['op']}")
        else:
            value = f"{t['value']:.6g}" if isinstance(t["value"], (float, np.floating)) else str(t["value"])
            parts.append(f"{t['feature']} {dict(eq='=', ne='!=', le='<=', gt='>')[t['op']]} {value}")
    return " AND ".join(parts)


def lot_contrasts(y, meta, exposed, observed):
    # Equal lot weighting. Within each lot, compare within matching device.
    frame = meta[["lot", "device"]].copy()
    frame["z"], frame["exposed"], frame["observed"] = np.log1p(y.to_numpy()), exposed, observed
    stats = frame[frame.observed].groupby(["lot", "device", "exposed"], sort=False).z.agg(["mean", "count"]).unstack("exposed")
    if ("mean", True) not in stats or ("mean", False) not in stats:
        return {}
    stats = stats.dropna(subset=[("mean", True), ("mean", False)])
    if stats.empty:
        return {}
    difference = stats[("mean", True)] - stats[("mean", False)]
    weights = np.minimum(stats[("count", True)], stats[("count", False)])
    effect = (difference * weights).groupby(level="lot", sort=False).sum() / weights.groupby(level="lot", sort=False).sum()
    return {lot: float(value) for lot, value in effect.items()}


def describe_rule(frame, y, meta, terms):
    a, obs = rule_masks(frame, terms)
    b = obs & ~a
    effects = lot_contrasts(y, meta, a, obs)
    return {"exposed_wafers": int(a.sum()), "comparison_wafers": int(b.sum()),
            "exposed_lots": int(meta.loc[a, "lot"].nunique()), "paired_lots": len(effects),
            "mean_density_exposed": float(y[a].mean()) if a.any() else None,
            "mean_density_comparison": float(y[b].mean()) if b.any() else None,
            "lot_adjusted_log_effect": float(np.mean(list(effects.values()))) if effects else None,
            "positive_lot_fraction": float(np.mean(np.array(list(effects.values())) > 0)) if effects else None}, effects


def encoded_descriptors(prep):
    descriptors = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            descriptors.extend({"feature": c, "kind": "numeric"} for c in cols)
            descriptors.extend({"feature": cols[i], "kind": "missing"} for i in trans.indicator_.features_)
        elif name == "cat":
            encoder = trans.named_steps["encode"]
            for c, categories in zip(cols, encoder.categories_):
                descriptors.extend({"feature": c, "kind": "category", "value": str(v)} for v in categories)
    return descriptors


def mine_candidates(X, y, meta, roles, model, cfg, notes):
    candidates, seen, stats = [], set(), {"equipment_pairs_tested": 0, "tree_paths_tested": 0}
    def add(terms, kind):
        signature = json.dumps(sorted(terms, key=lambda t: (t["feature"], t["op"], str(t.get("value")))), sort_keys=True)
        if signature in seen:
            return
        seen.add(signature)
        description, effects = describe_rule(X, y, meta, terms)
        if description["exposed_wafers"] < cfg["min_rule_wafers"] or description["comparison_wafers"] < cfg["min_rule_wafers"]:
            return
        if description["paired_lots"] < cfg["min_rule_lots"]:
            return
        if description["lot_adjusted_log_effect"] <= 0:
            return
        # Ranking is discovery-only and not a p-value.
        description["discovery_rank_score"] = description["lot_adjusted_log_effect"] * math.sqrt(description["paired_lots"]) * description["positive_lot_fraction"]
        candidates.append({"kind": kind, "terms": terms, "rule": rule_text(terms), "discovery": description})
    equipment = [c for c in X if roles.get(c) == "equipment"]
    if len(equipment) > cfg["max_pair_features"]:
        # No outcome-driven equipment shortlist: explicit limit, documented truncation.
        notes.append(f"Pair search limited to first {cfg['max_pair_features']} of {len(equipment)} equipment columns; raise max_pair_features.")
        equipment = equipment[:cfg["max_pair_features"]]
    levels = {}
    for c in equipment:
        counts = X[c].value_counts()
        eligible = list(counts[counts >= cfg["min_rule_wafers"]].index)
        if len(eligible) > cfg["max_equipment_levels"]:
            notes.append(f"Equipment levels limited for {c}; raise max_equipment_levels to search the rest.")
        levels[c] = eligible[:cfg["max_equipment_levels"]]
        for value in levels[c]:
            add([{"feature": c, "op": "eq", "value": str(value)}], "equipment_single")
    capped = False
    for a, b in itertools.combinations(equipment, 2):
        for va, vb in itertools.product(levels[a], levels[b]):
            if stats["equipment_pairs_tested"] >= cfg["max_pair_candidates"]:
                capped = True
                break
            stats["equipment_pairs_tested"] += 1
            add([{"feature": a, "op": "eq", "value": str(va)},
                 {"feature": b, "op": "eq", "value": str(vb)}], "equipment_pair")
        if capped:
            break
    if capped:
        notes.append("Equipment pair candidate limit reached; search is incomplete. Raise max_pair_candidates if needed.")
    # Numeric cutpoints + single categorical contrasts remain visible regardless of model paths.
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            for value in X[c].dropna().quantile([0.25, 0.5, 0.75]).unique():
                for op in ["le", "gt"]:
                    add([{"feature": c, "op": op, "value": float(value)}], "numeric_range")
        elif c not in equipment and roles.get(c) != "device":
            for value in X[c].value_counts().head(12).index:
                add([{"feature": c, "op": "eq", "value": str(value)}], "category_single")
        if X[c].isna().sum() >= cfg["min_rule_wafers"]:
            add([{"feature": c, "op": "missing"}], "missingness")
    descriptors = encoded_descriptors(model.named_steps["prep"])
    # Shallow trees restrict complexity of proposed two/three-condition rules.
    encoded = model.named_steps["prep"].transform(X)
    miner = ExtraTreesRegressor(n_estimators=60, max_depth=cfg["max_rule_depth"],
                               min_samples_leaf=cfg["min_rule_wafers"], max_features=0.8,
                               random_state=cfg["seed"] + 1, n_jobs=cfg["n_jobs"])
    miner.fit(encoded, np.log1p(y))
    for estimator in miner.estimators_:
        tree = estimator.tree_
        def walk(node, terms):
            if stats["tree_paths_tested"] >= cfg["max_tree_candidates"]:
                return
            if tree.feature[node] < 0:
                stats["tree_paths_tested"] += 1
                if terms:
                    add(terms, "tree_rule")
                return
            desc = descriptors[tree.feature[node]]
            threshold = float(tree.threshold[node])
            for left in [True, False]:
                term = {"feature": desc["feature"]}
                if desc["kind"] == "numeric":
                    term.update(op="le" if left else "gt", value=threshold)
                elif desc["kind"] == "missing":
                    term.update(op="observed" if left else "missing")
                elif desc["value"] == MISSING:
                    term.update(op="observed" if left else "missing")
                else:
                    term.update(op="ne" if left else "eq", value=desc["value"])
                # Device is used for adjustment; don't nominate device as process root cause.
                if roles.get(term["feature"]) != "device":
                    walk(tree.children_left[node] if left else tree.children_right[node], terms + [term])
                else:
                    walk(tree.children_left[node] if left else tree.children_right[node], terms)
        walk(0, [])
    if stats["tree_paths_tested"] >= cfg["max_tree_candidates"]:
        notes.append("Tree-rule search reached its configured candidate limit.")
    candidates.sort(key=lambda c: c["discovery"]["discovery_rank_score"], reverse=True)
    # Suppress rules with identical exposure+eligibility masks in discovery data.
    diverse, masks = [], set()
    for candidate in candidates:
        a, obs = rule_masks(X, candidate["terms"])
        key = a.tobytes() + obs.tobytes()
        if key not in masks:
            diverse.append(candidate)
            masks.add(key)
    stats["supported_discovery_candidates"] = len(diverse)
    log(f"  {stats['equipment_pairs_tested']} equipment combinations; {len(diverse)} supported candidates")
    # Keep source-set diversity: a single pair with many threshold variants must
    # not crowd every independent timing/order lead out of the final report.
    selected, source_counts = [], {}
    selected_ids = set()
    kinds = list(dict.fromkeys(c["kind"] for c in diverse))
    ordered = [next(c for c in diverse if c["kind"] == kind) for kind in kinds] + diverse
    for candidate in ordered:
        if id(candidate) in selected_ids:
            continue
        source_set = tuple(sorted({t["feature"] for t in candidate["terms"]}))
        if source_counts.get(source_set, 0) >= 2:
            continue
        selected.append(candidate)
        selected_ids.add(id(candidate))
        source_counts[source_set] = source_counts.get(source_set, 0) + 1
        if len(selected) >= cfg["max_findings"]:
            break
    selected.sort(key=lambda c: c["discovery"]["discovery_rank_score"], reverse=True)
    stats["locked_validation_candidates"] = len(selected)
    return selected, stats


def sign_flip_p(effects, rng):
    values = np.asarray(list(effects.values()), dtype=float)
    if len(values) < 2:
        return None
    observed = abs(values.mean())
    if len(values) <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=len(values))))
        return float(np.mean(np.abs((signs * values).mean(axis=1)) >= observed - 1e-12))
    signs = rng.choice([-1, 1], size=(20000, len(values)))
    return float((1 + np.sum(np.abs((signs * values).mean(axis=1)) >= observed - 1e-12)) / 20001)


def interval(effects, rng, repeats):
    values = np.asarray(list(effects.values()), float)
    if len(values) < 3:
        return None, None
    means = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def bh_adjust(pvalues):
    p = np.array([v if v is not None else 1.0 for v in pvalues], float)
    if not len(p):
        return []
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    output = np.empty(len(p))
    output[order] = np.minimum(1, adjusted)
    return [float(v) if original is not None else None for v, original in zip(output, pvalues)]


def pair_synergy(frame, y, meta, terms):
    if len(terms) != 2 or any(t["op"] != "eq" for t in terms):
        return None, {}
    a, b = [term_mask(frame, t) for t in terms]
    obs = frame[[t["feature"] for t in terms]].notna().all(axis=1).to_numpy()
    d = meta.copy()
    d["a"], d["b"], d["obs"], d["z"] = a, b, obs, np.log1p(y.to_numpy())
    bylot = {}
    for (lot, _), g in d[d.obs].groupby(["lot", "device"]):
        means = g.groupby(["a", "b"]).z.mean()
        if len(means) == 4:
            delta = means.loc[(True, True)] - means.loc[(True, False)] - means.loc[(False, True)] + means.loc[(False, False)]
            bylot.setdefault(lot, []).append(float(delta))
    effects = {lot: float(np.mean(vals)) for lot, vals in bylot.items()}
    return (float(np.mean(list(effects.values()))) if effects else None), effects


def validate_candidates(candidates, X, y, meta, cfg):
    rng = np.random.default_rng(cfg["seed"] + 2)
    pvalues = []
    for candidate in candidates:
        summary, effects = describe_rule(X, y, meta, candidate["terms"])
        a, obs = rule_masks(X, candidate["terms"])
        b = obs & ~a
        summary["bad_rate_exposed"] = float((y[a] >= cfg["threshold"]).mean()) if a.any() else None
        summary["bad_rate_comparison"] = float((y[b] >= cfg["threshold"]).mean()) if b.any() else None
        adequate = (summary["paired_lots"] >= cfg["min_rule_lots"] and
                    summary["exposed_wafers"] >= cfg["min_rule_wafers"] and
                    summary["comparison_wafers"] >= cfg["min_rule_wafers"])
        p = sign_flip_p(effects, rng) if adequate else None
        summary["p_lot_signflip"] = p
        lo, hi = interval(effects, rng, cfg["bootstrap_repeats"]) if adequate else (None, None)
        summary["log_effect_ci_low"], summary["log_effect_ci_high"] = lo, hi
        summary["adequate_validation_support"] = adequate
        candidate["validation"] = summary
        candidate["validation_lot_effects"] = effects
        if candidate["kind"] == "equipment_pair":
            synergy, synergy_effects = pair_synergy(X, y, meta, candidate["terms"])
            summary["synergy_log_difference_in_differences"] = synergy
            summary["synergy_four_cell_lots"] = len(synergy_effects)
            candidate["synergy_note"] = "Descriptive only; requires all four equipment exposure cells within lot/device. No separate significance claim."
        pvalues.append(p)
    for candidate, q in zip(candidates, bh_adjust(pvalues)):
        val = candidate["validation"]
        val["q_bh"] = q
        if not val["adequate_validation_support"]:
            status = "insufficient_validation_support"
        elif val["lot_adjusted_log_effect"] <= 0:
            status = "direction_not_repeated"
        elif q is not None and q <= 0.05:
            status = "heldout_association_q_le_0.05"
        else:
            status = "positive_direction_exploratory"
        candidate["status"] = status
    return candidates


def exploratory_correlations(X, y, meta):
    rows = []
    keys = [meta.lot, meta.device]
    centered_y = np.log1p(y) - np.log1p(y).groupby(keys).transform("mean")
    for c in X:
        if not pd.api.types.is_numeric_dtype(X[c]):
            continue
        observed = X[c].notna()
        if observed.sum() < 5 or X.loc[observed, c].nunique() < 2:
            continue
        x = X[c]
        centered = x - x.groupby(keys).transform("mean")
        raw_rho = float(spearmanr(x[observed], y[observed]).statistic)
        ok = observed & centered_y.notna()
        rho = float(spearmanr(centered[ok], centered_y[ok]).statistic) if centered[ok].nunique() > 1 else np.nan
        rows.append({"feature": c, "spearman_raw": raw_rho,
                     "spearman_lot_device_centered_log_target": rho,
                     "observed_wafers": int(observed.sum()),
                     "note": "Discovery data only. Descriptive, not a significance test."})
    return pd.DataFrame(rows)


def write_json(path, value):
    def normal(v):
        if isinstance(v, dict):
            return {str(k): normal(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [normal(x) for x in v]
        if isinstance(v, (np.integer, np.bool_)):
            return v.item()
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v
    Path(path).write_text(json.dumps(normal(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def safe_csv(frame, path):
    # Prevent spreadsheet formula execution in generated string cells.
    frame = frame.copy()
    for c in frame:
        if frame[c].dtype == object:
            frame[c] = frame[c].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def plot_report(y, pred, baseline, candidates, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].hist(y, bins=25, color="#256f89", edgecolor="white")
    axes[0].set(xlabel="Inline defect density", ylabel="Validation wafers", title="Held-out outcome distribution")
    axes[1].scatter(y, pred, c="#256f89", alpha=0.7, s=22)
    upper = max(float(np.max(y)), float(np.max(pred)), 0.1)
    axes[1].plot([0, upper], [0, upper], color="#b85c38", linestyle="--")
    axes[1].set(xlabel="Observed density", ylabel="Predicted density", title="Predictions on unseen lots")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=135)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def render_report(out, summary, candidates, importance, image_data):
    def table(df, limit=30):
        return df.head(limit).to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}") if len(df) else "<p>No rows.</p>"
    performance = pd.DataFrame(summary["discovery_cv"] + [{"model": "selected_model_final_holdout", **summary["holdout_regression"]}])
    cards = []
    for i, c in enumerate(candidates, 1):
        v, d = c["validation"], c["discovery"]
        stats = pd.DataFrame([{ "set": "Discovery", **d}, {"set": "Validation", **v}])
        show = ["set", "exposed_wafers", "comparison_wafers", "paired_lots", "mean_density_exposed", "mean_density_comparison", "lot_adjusted_log_effect", "positive_lot_fraction"]
        details = html.escape(json.dumps(c["terms"], indent=2))
        q = "unavailable" if v["q_bh"] is None else f"{v['q_bh']:.4g}"
        effects = pd.DataFrame([{"lot": lot, "adjusted_log_effect": effect} for lot, effect in c["validation_lot_effects"].items()])
        cards.append(f"<article><h3>F{i:03d}: {html.escape(c['kind'])}</h3><p class='rule'>{html.escape(c['rule'])}</p>"
                     f"<p><b>{html.escape(c['status'])}</b> · validation BH q: {q}</p>{table(stats[show])}"
                     f"<details><summary>Lot evidence and exact rule</summary>{table(effects)}<pre>{details}</pre></details></article>")
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in summary["notes"])
    sampling = table(pd.DataFrame(summary.get("sampling_cohorts", [])))
    model_state = "Model improved over the device-aware median baseline on held-out log MAE." if summary["holdout_regression"]["mae_log1p"] < summary["holdout_regression"]["baseline_mae_log1p"] else "Model did not improve over the device-aware median baseline on held-out log MAE. Treat rankings cautiously."
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wafer Insight — inline defect investigation</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:#172a36;background:#eef2f5;margin:0}}
main{{max-width:1250px;margin:25px auto;padding:26px;background:white;border-radius:14px}}
h1,h2,h3{{line-height:1.2}} h1{{color:#195b75}} h2{{margin-top:32px}} article{{padding:18px;margin:18px 0;border:1px solid #d4dfe7;border-radius:10px;overflow:auto}}
.banner{{padding:14px 20px;background:#fff3dd;border-left:5px solid #b85c38}} .rule{{font-family:monospace;overflow-wrap:anywhere}}
table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto}} th,td{{padding:8px;border-bottom:1px solid #dae2e8;text-align:left;white-space:nowrap}}
th{{background:#eef4f8}} img{{width:100%;max-width:1100px}} details{{margin-top:12px}} pre{{white-space:pre-wrap}}
input{{padding:9px;width:95%;margin:10px 0;border:1px solid #ccd8df}} a{{color:#195b75}}
</style><main><h1>Wafer Insight</h1><p>Offline inline-defect investigation · v{VERSION} · bad wafer: defect_density ≥ {summary['threshold']}</p>
<p>{summary['wafers']} wafers · {summary['lots']} lots · {summary['features']} predictors · {len(summary['discovery_lots'])} discovery lots / {len(summary['validation_lots'])} validation lots</p>
<div class="banner">Associations are investigation leads, not established causes. Equipment pairs indicate co-exposure;
interaction synergy is a separate descriptive four-cell contrast. Holdout results become exploratory if you change settings after inspecting them.</div>
<h2>Inspection coverage</h2>{sampling}<p>Analysis covers measured wafers only. Fixed wafer-number sampling limits inference about unobserved wafers/positions.
See sampling_summary.csv for wafer numbers per lot and feature_coverage.csv for slot, sequence, and timing ranges.</p>
<h2>Model performance</h2><p>{html.escape(model_state)}</p>{table(performance)}
<p>Models predict log(1+density), then convert to density. Baseline is the discovery device median (overall median for an unseen device).</p>
<img alt="Validation target histogram and observed versus predicted defect density" src="data:image/png;base64,{image_data}">
<h2>Threshold classification</h2><pre>{html.escape(json.dumps(summary['holdout_classification'], indent=2))}</pre>
<h2>Candidate findings</h2><p>Ranked on discovery data only. Effects compare exposed/comparison wafers within lot/device, then weight lots equally.
Confidence intervals resample validation lot effects. Sign-flip p-values assume symmetric independent lot effects; BH q-values cover the selected finding family.
Few lots, shared runs, unmeasured confounding, and correlated predictors limit interpretation. BH's usual guarantees require assumptions about dependence among tests;
overlapping rules are correlated. A positive direction does not establish significance.</p>
<input id="filter" aria-label="Filter findings" placeholder="Filter rules, equipment, or status"><div id="findings">{''.join(cards) if cards else '<p>No candidates met discovery support requirements.</p>'}</div>
<h2>Held-out model feature importance</h2><p>Increase in log-scale MAE after shuffling a feature within device. Negative/near-zero values do not establish absence of an effect.
Correlated features can mask one another. These importances are descriptive model explanations, not p-values; do not use them to retune this holdout.</p>{table(importance)}
<h2>Cleaning and assumptions</h2><ul>{notes}</ul>
<h2>Companion files</h2><p>Open the CSVs locally for full results: findings.csv, finding_wafers.csv, validation_lot_effects.csv,
wafer_predictions.csv, feature_importance.csv, numeric_correlations_discovery.csv, cleaning_audit.csv, cleaning_issues.csv, cv_folds.csv, and column_review.csv.
Exact rules, settings, versions, and input SHA-256 are in findings.json, used_config.json, and summary.json.</p>
<p>No remote resources are loaded by this report.</p></main><script>
document.getElementById('filter').addEventListener('input',function(){{const q=this.value.toLowerCase();document.querySelectorAll('article').forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(q));}});
</script></html>"""
    (out / "report.html").write_text(document, encoding="utf-8")


def profile(input_path, out, config_path=None, encoding="utf-8-sig", delimiter=","):
    raw = load_csv(input_path, encoding, delimiter)
    cfg = read_config(config_path, raw)
    data, audit, issues = clean(raw, cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg)
    review = pd.DataFrame(audit)
    safe_csv(review, out / "column_review.csv")
    safe_csv(pd.DataFrame(issues, columns=["column", "value", "count", "reason", "action"]), out / "cleaning_issues.csv")
    log(f"Profile created: {out.resolve()}\nReview config.json and column_review.csv before running.")
    return cfg


def sampling_summary(meta, X):
    rows = []
    for lot, indices in meta.groupby("lot", sort=False).groups.items():
        group = meta.loc[indices]
        sizes = group.actual_lot_size.dropna().unique()
        actual = float(sizes[0]) if len(sizes) == 1 else np.nan
        rows.append({"lot": lot, "inspected_wafers": len(group),
                     "wafer_numbers": " | ".join(sorted(group.wafer_number.unique())),
                     "actual_lot_size": actual,
                     "measured_fraction": len(group) / actual if np.isfinite(actual) and actual > 0 else np.nan,
                     "coverage_labels": " | ".join(sorted(group.inspection_coverage.unique())),
                     "sampling_schemes": " | ".join(sorted(group.sampling_scheme.unique()))})
    return pd.DataFrame(rows, columns=["lot", "inspected_wafers", "wafer_numbers", "actual_lot_size", "measured_fraction", "coverage_labels", "sampling_schemes"])


def insufficient_report(out, input_path, cfg, X, y, meta, notes, reasons):
    summary = {"version": VERSION, "status": "insufficient_data", "reasons": reasons,
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
               "wafers": len(X), "lots": int(meta.lot.nunique()), "features": X.shape[1],
               "threshold": cfg["threshold"], "notes": notes}
    safe_csv(pd.concat([meta, y.rename("defect_density"), X], axis=1), out / "cleaned_features.csv")
    safe_csv(sampling_summary(meta, X), out / "sampling_summary.csv")
    safe_csv(pd.DataFrame(columns=["finding_id", "rule", "status"]), out / "findings.csv")
    write_json(out / "used_config.json", cfg)
    write_json(out / "findings.json", [])
    write_json(out / "summary.json", summary)
    bullets = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
    notehtml = "".join(f"<li>{html.escape(n)}</li>" for n in notes)
    (out / "report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Wafer Insight — insufficient data</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:950px;margin:40px auto;padding:20px;color:#173345}}h1{{color:#a24b27}}</style>
<h1>Insufficient data for this analysis</h1><p>{len(X)} usable inspected wafers · {meta.lot.nunique()} lots · {X.shape[1]} variable predictors.</p>
<ul>{bullets}</ul><p>No model-based correlations or significance claims were produced. Review the cleaning audit, missing targets,
column types, and exclusions. Additional independently measured lots or a broader observed feature range may help.</p>
<h2>Assumptions and cleaning</h2><ul>{notehtml}</ul></html>""", encoding="utf-8")
    log(f"Insufficient data: {'; '.join(reasons)}\nReport: {(out / 'report.html').resolve()}")
    return summary, []


def run_analysis(input_path, out, config_path=None, encoding="utf-8-sig", delimiter=",", threshold=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise ValueError("Output already contains an analysis. Choose a new output folder to preserve prior results.")
    log("1/6 Reading and cleaning CSV")
    raw = load_csv(input_path, encoding, delimiter)
    cfg = read_config(config_path, raw)
    if threshold is not None:
        cfg["threshold"] = threshold
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative.")
    notes = ["X/no-data and no-wafer are indistinguishable in this input. Missingness associations may reflect route or logging behavior.",
             "Raw wafer/lot/run/batch/carrier IDs and raw absolute timestamps are not predictors.",
             "Lot grouping is the validation unit. Shared cross-lot equipment runs can still create dependence; "
             "this program does not claim to isolate every run-level confounder."]
    data, audit, issues = clean(raw, cfg)
    safe_csv(pd.DataFrame(audit), out / "cleaning_audit.csv")
    safe_csv(pd.DataFrame(issues, columns=["column", "value", "count", "reason", "action"]), out / "cleaning_issues.csv")
    data = resolve_last_events(data, cfg, notes)
    X, y, meta, roles = build_features(data, cfg, audit, issues, notes)
    safe_csv(pd.DataFrame(audit), out / "cleaning_audit.csv")
    safe_csv(pd.DataFrame(audit), out / "column_review.csv")
    safe_csv(pd.DataFrame(issues, columns=["column", "value", "count", "reason", "action"]), out / "cleaning_issues.csv")
    reasons = []
    if len(X) < 40:
        reasons.append("Fewer than 40 usable inspected wafers; this version requires 40 for model discovery plus validation.")
    if meta.lot.nunique() < 8:
        reasons.append("Fewer than 8 lots for a discovery/validation split.")
    if y.nunique() < 2:
        reasons.append("Inspection target has no usable variation.")
    if X.shape[1] == 0:
        reasons.append("No variable usable predictors after cleaning and exclusions.")
    if reasons:
        return insufficient_report(out, input_path, cfg, X, y, meta, notes, reasons)
    if cfg.get("validation_lots"):
        selected = {str(v) for v in cfg["validation_lots"]}
        missing = selected - set(meta.lot)
        if missing:
            raise ValueError("Explicit validation lots have no usable measured wafers: " + ", ".join(sorted(missing)))
        train, test = np.flatnonzero(~meta.lot.isin(selected)), np.flatnonzero(meta.lot.isin(selected))
        if len(selected) < 3 or meta.iloc[train].lot.nunique() < 3:
            return insufficient_report(out, input_path, cfg, X, y, meta, notes,
                                       ["Explicit validation needs at least 3 measured lots and 3 remaining discovery lots."])
        notes.append("Final validation uses explicitly designated lots. Choose these before outcome inspection.")
    else:
        ntest = max(3, math.ceil(meta.lot.nunique() * cfg["holdout_fraction"] - 1e-9))
        splitter = GroupShuffleSplit(n_splits=1, test_size=ntest, random_state=cfg["seed"])
        train, test = next(splitter.split(X, y, meta.lot))
    assert set(meta.iloc[train].lot).isdisjoint(meta.iloc[test].lot)
    if meta.iloc[train].lot.nunique() < 3:
        raise ValueError("Too few discovery lots after split.")
    # Constant discovery predictors cannot support discovery. Holdout-only values never nominate features.
    usable = X.iloc[train].nunique(dropna=True) >= 2
    X = X.loc[:, usable]
    if X.shape[1] == 0:
        return insufficient_report(out, input_path, cfg, X, y, meta, notes,
                                   ["All predictors are constant in discovery lots; no discovery association can be learned."])
    if y.iloc[train].nunique() < 2:
        return insufficient_report(out, input_path, cfg, X, y, meta, notes,
                                   ["Inspection target has no variation in discovery lots."])
    trainX, testX = X.iloc[train].reset_index(drop=True), X.iloc[test].reset_index(drop=True)
    trainY, testY = y.iloc[train].reset_index(drop=True), y.iloc[test].reset_index(drop=True)
    trainmeta, testmeta = meta.iloc[train].reset_index(drop=True), meta.iloc[test].reset_index(drop=True)
    safe_csv(sampling_summary(meta, X), out / "sampling_summary.csv")
    sequence_coverage = []
    for partition, frame, mm in [("discovery", trainX, trainmeta), ("validation", testX, testmeta)]:
        for c in frame:
            if roles.get(c) in ["sequence", "slot", "timing"]:
                sequence_coverage.append({"set": partition, "feature": c,
                                          "observed_wafers": int(frame[c].notna().sum()),
                                          "observed_lots": int(mm.loc[frame[c].notna(), "lot"].nunique()),
                                          "minimum": frame[c].min(), "maximum": frame[c].max(),
                                          "unique_values": int(frame[c].nunique())})
    safe_csv(pd.DataFrame(sequence_coverage, columns=["set", "feature", "observed_wafers", "observed_lots", "minimum", "maximum", "unique_values"]), out / "feature_coverage.csv")
    log(f"  {len(X)} wafers, {meta.lot.nunique()} lots, {X.shape[1]} predictors; holding out {testmeta.lot.nunique()} lots")
    log("2/6 Fitting and evaluating discovery models with lot-grouped cross-validation")
    model, cv_metrics, folds = select_models(X, y, meta, train, cfg, notes)
    log("3/6 Mining equipment combinations and shallow multi-condition rules on discovery lots")
    candidates, search_stats = mine_candidates(trainX, trainY, trainmeta, roles, model, cfg, notes)
    log("4/6 Checking locked findings on held-out lots")
    candidates = validate_candidates(candidates, testX, testY, testmeta, cfg)
    pred = predict_density(model, testX)
    baseline = baseline_predictions(trainY, trainmeta, testmeta)
    holdout_metrics = scores(testY, pred, baseline)
    class_metrics = {"available": False, "reason": "Insufficient training class support or only one class in validation.",
                     "threshold": cfg["threshold"]}
    badtrain, badtest = (trainY >= cfg["threshold"]).astype(int), (testY >= cfg["threshold"]).astype(int)
    probability = np.full(len(testX), np.nan)
    if badtrain.nunique() == 2 and badtrain.value_counts().min() >= 8:
        classifier = make_model(trainX, cfg, classification=True)
        classifier.fit(trainX, badtrain)
        probability = classifier.predict_proba(testX)[:, 1]
        if badtest.nunique() == 2:
            class_metrics = {"available": True, "threshold": cfg["threshold"],
                             "roc_auc": float(roc_auc_score(badtest, probability)),
                             "average_precision": float(average_precision_score(badtest, probability)),
                             "baseline_average_precision_prevalence": float(badtest.mean()),
                             "note": "Fixed ExtraTrees classifier; probabilities are uncalibrated investigation scores."}
    log("5/6 Computing held-out importance and writing evidence tables")
    importance = permutation_importance(model, testX, testY, testmeta, cfg)
    safe_csv(importance, out / "feature_importance.csv")
    safe_csv(exploratory_correlations(trainX, trainY, trainmeta), out / "numeric_correlations_discovery.csv")
    rows, evidence, lotrows, cohortrows = [], [], [], []
    for i, c in enumerate(candidates, 1):
        c["finding_id"] = fid = f"F{i:03d}"
        rows.append({"finding_id": fid, "kind": c["kind"], "rule": c["rule"], "status": c["status"],
                     **{f"discovery_{k}": v for k, v in c["discovery"].items()},
                     **{f"validation_{k}": v for k, v in c["validation"].items()}})
        for partition, f, yy, mm in [("discovery", trainX, trainY, trainmeta), ("validation", testX, testY, testmeta)]:
            a, obs = rule_masks(f, c["terms"])
            for j in np.flatnonzero(a):
                evidence.append({"finding_id": fid, "set": partition, **mm.iloc[j].to_dict(),
                                 "defect_density": float(yy.iloc[j]), "bad": bool(yy.iloc[j] >= cfg["threshold"])})
        for lot, effect in c["validation_lot_effects"].items():
            lotrows.append({"finding_id": fid, "lot": lot, "adjusted_log_effect": effect})
        for (coverage, scheme), indices in testmeta.groupby(["inspection_coverage", "sampling_scheme"]).groups.items():
            indices = list(indices)
            cohort_stats, _ = describe_rule(testX.iloc[indices].reset_index(drop=True),
                                           testY.iloc[indices].reset_index(drop=True),
                                           testmeta.iloc[indices].reset_index(drop=True), c["terms"])
            cohortrows.append({"finding_id": fid, "inspection_coverage": coverage, "sampling_scheme": scheme,
                               **cohort_stats, "note": "Descriptive subgroup check; no separate significance test."})
    safe_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=["finding_id", "rule", "status"]), out / "findings.csv")
    safe_csv(pd.DataFrame(evidence, columns=["finding_id", "set", *meta.columns, "defect_density", "bad"]), out / "finding_wafers.csv")
    safe_csv(pd.DataFrame(lotrows, columns=["finding_id", "lot", "adjusted_log_effect"]), out / "validation_lot_effects.csv")
    safe_csv(pd.DataFrame(cohortrows) if cohortrows else pd.DataFrame(columns=["finding_id", "inspection_coverage", "sampling_scheme"]), out / "validation_cohort_effects.csv")
    wafer_output = meta.copy()
    wafer_output["defect_density"], wafer_output["bad"] = y, y >= cfg["threshold"]
    wafer_output["set"] = "discovery"
    wafer_output.loc[test, "set"] = "validation"
    wafer_output["heldout_predicted_density"] = np.nan
    wafer_output["heldout_bad_score_uncalibrated"] = np.nan
    wafer_output.loc[test, "heldout_predicted_density"] = pred
    wafer_output.loc[test, "heldout_bad_score_uncalibrated"] = probability
    safe_csv(wafer_output, out / "wafer_predictions.csv")
    safe_csv(pd.concat([meta, y.rename("defect_density"), X], axis=1), out / "cleaned_features.csv")
    safe_csv(pd.DataFrame(folds), out / "cv_folds.csv")
    write_json(out / "findings.json", candidates)
    write_json(out / "used_config.json", cfg)
    summary = {"version": VERSION, "status": "analysis_complete", "created_utc": datetime.now(timezone.utc).isoformat(),
               "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
               "input_rows": len(raw), "wafers": len(X), "lots": int(meta.lot.nunique()), "features": X.shape[1],
               "threshold": cfg["threshold"], "discovery_lots": sorted(trainmeta.lot.unique()),
               "validation_lots": sorted(testmeta.lot.unique()), "discovery_cv": cv_metrics,
               "holdout_regression": holdout_metrics, "holdout_classification": class_metrics,
               "search": search_stats, "notes": notes,
               "sampling_cohorts": [{"inspection_coverage": coverage, "sampling_scheme": scheme,
                                     "inspected_wafers": len(indices), "lots": int(meta.loc[indices, "lot"].nunique())}
                                    for (coverage, scheme), indices in meta.groupby(["inspection_coverage", "sampling_scheme"]).groups.items()],
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}}
    log("6/6 Rendering self-contained offline report")
    picture = plot_report(testY, pred, baseline, candidates, out)
    render_report(out, summary, candidates, importance, picture)
    write_json(out / "summary.json", summary)
    log(f"Done: {(out / 'report.html').resolve()}")
    return summary, candidates


def generate_demo(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5440)
    rows = []
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    for lot in range(25):
        device = "D1" if lot % 2 else "D2"
        for wafer in range(1, 15):
            a, b = rng.choice(["ET1001", "ET1002"]), rng.choice(["CV2001", "CV2002"])
            queue = float(rng.uniform(0.5, 20))
            end = base + pd.Timedelta(days=lot/2, minutes=wafer*4)
            start = end + pd.Timedelta(hours=queue)
            density = 0.12 + rng.uniform(0.03, 0.15)
            if a == "ET1002" and b == "CV2002":
                density += 4.0
            if queue > 14 and wafer >= 10:
                density += 2.7
            rows.append({"WaferID": f"4-{1234500+lot}-{wafer:02}", "device_id": device,
                         "defect_density": round(density, 4), "inspection_time": str(start + pd.Timedelta(hours=5)),
                         "equipment_4070_5440": a, "equipment_4070_5450": b,
                         "end_time_4070_5440": str(end), "start_time_4070_5450": str(start),
                         "boatslot_4074_5440": f"{rng.integers(1,100):03}",
                         "proc_seq_4074_5440": wafer, "robot_4074_5440": rng.choice(["A", "B", "C"]),
                         "equipment_4080_5440": "ST0001" if density < 2 else "ST0002",
                         "foupslot_4080_5440": wafer,
                         "pressure_4070_5440": "X" if rng.random() < 0.06 else round(rng.uniform(1,3),3)})
    raw = pd.DataFrame(rows)
    safe_csv(raw, out / "demo.csv")
    cfg = infer_config(raw.astype(str))
    cfg["timing_intervals"] = [{"name": "queue_5440_to_5450_hours", "start": "end_time_4070_5440", "end": "start_time_4070_5450", "unit": "hours"}]
    write_json(out / "demo_config.json", cfg)
    log(f"Synthetic demo written to {out.resolve()}; includes planted pair and queue/order effects plus a misleading sorter ID.")


def gui():
    # Standard-library Tkinter only. Background work keeps the interface responsive.
    import queue
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    root = tk.Tk()
    root.title("Wafer Insight — offline inline defect investigation")
    root.geometry("1000x760")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    inputs = {}
    for label, key in [("Input CSV", "input"), ("Configuration JSON", "config"), ("Output folder", "output")]:
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label, width=21).pack(side="left")
        inputs[key] = tk.StringVar()
        ttk.Entry(row, textvariable=inputs[key]).pack(side="left", fill="x", expand=True)
        def browse(k=key):
            value = filedialog.askdirectory() if k == "output" else filedialog.askopenfilename(filetypes=[("CSV" if k=="input" else "JSON", "*.csv" if k=="input" else "*.json")])
            if value:
                inputs[k].set(value)
            if k == "config" and value:
                editor.delete("1.0", "end")
                editor.insert("1.0", Path(value).read_text(encoding="utf-8-sig"))
        ttk.Button(row, text="Browse", command=browse).pack(side="right")
    ttk.Label(frame, text="1. Choose a CSV and output folder. 2. Profile. 3. Review/edit JSON. 4. Save configuration. 5. Run analysis.").pack(anchor="w", pady=8)
    ttk.Label(frame, text="Column overrides, value_map, timing_intervals, sequence_groups, and exclusions are editable below.").pack(anchor="w")
    editor = tk.Text(frame, height=21, wrap="none", font=("Consolas", 10))
    editor.pack(fill="both", expand=True, pady=6)
    controls = ttk.Frame(frame)
    controls.pack(fill="x")
    messages = tk.Text(frame, height=9, wrap="word", state="disabled")
    messages.pack(fill="x", pady=8)
    events = queue.Queue()
    buttons = []
    class QueueWriter:
        def write(self, text):
            events.put(("text", text))
        def flush(self):
            pass
    def save_config():
        try:
            value = json.loads(editor.get("1.0", "end"))
            path = inputs["config"].get() or str(Path(inputs["output"].get()) / "config.json")
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            write_json(path, value)
            inputs["config"].set(path)
            messagebox.showinfo("Saved", path)
        except Exception as e:
            messagebox.showerror("Configuration error", str(e))
    def start(action):
        source, dest, config = [inputs[k].get() for k in ["input", "output", "config"]]
        if not source or not dest:
            messagebox.showerror("Missing paths", "Select input CSV and output folder.")
            return
        if action == "run":
            if not config:
                messagebox.showerror("Configuration required", "Profile and save the reviewed configuration first.")
                return
            try:
                write_json(config, json.loads(editor.get("1.0", "end")))
            except Exception as e:
                messagebox.showerror("Configuration error", str(e))
                return
        for b in buttons:
            b.configure(state="disabled")
        def work():
            old = sys.stdout
            sys.stdout = QueueWriter()
            try:
                if action == "profile":
                    cfg = profile(source, dest, config or None)
                    events.put(("profile", (cfg, str(Path(dest) / "config.json"))))
                else:
                    run_analysis(source, dest, config)
            except Exception as e:
                events.put(("error", str(e)))
            finally:
                sys.stdout = old
                events.put(("done", None))
        threading.Thread(target=work, daemon=True).start()
    for text_, action in [("Profile CSV", lambda: start("profile")), ("Save configuration", save_config), ("Run analysis", lambda: start("run"))]:
        b = ttk.Button(controls, text=text_, command=action)
        b.pack(side="left", padx=4)
        buttons.append(b)
    def poll():
        while not events.empty():
            kind, payload = events.get_nowait()
            if kind == "text":
                messages.configure(state="normal")
                messages.insert("end", payload)
                messages.see("end")
                messages.configure(state="disabled")
            elif kind == "profile":
                cfg, path = payload
                editor.delete("1.0", "end")
                editor.insert("1.0", json.dumps(cfg, indent=2))
                inputs["config"].set(path)
            elif kind == "error":
                messagebox.showerror("Analysis stopped", payload)
            elif kind == "done":
                for b in buttons:
                    b.configure(state="normal")
        root.after(150, poll)
    poll()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["profile", "run"]:
        sub = commands.add_parser(command)
        sub.add_argument("--input", required=True, help="Wide CSV file")
        sub.add_argument("--out", required=True, help="Output directory")
        sub.add_argument("--config", help="Editable JSON configuration")
        sub.add_argument("--encoding", default="utf-8-sig", help="Use cp1252 for older Windows exports")
        sub.add_argument("--delimiter", default=",")
        if command == "run":
            sub.add_argument("--threshold", type=float)
    sub = commands.add_parser("demo")
    sub.add_argument("--out", default="demo")
    commands.add_parser("gui")
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "gui":
            gui()
        elif command == "demo":
            generate_demo(args["out"])
        else:
            args["input_path"] = args.pop("input")
            args["config_path"] = args.pop("config")
            (profile if command == "profile" else run_analysis)(**args)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
