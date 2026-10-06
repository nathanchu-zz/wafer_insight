"""Meaningful regression checks using synthetic data; no company data or network."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import wafer_insight as w


def config(raw):
    return w.infer_config(raw.astype(str))


def features(raw, cfg=None):
    cfg = cfg or config(raw)
    data, audit, issues = w.clean(raw.astype(str), cfg)
    notes = []
    data = w.resolve_last_events(data, cfg, notes)
    return (*w.build_features(data, cfg, audit, issues, notes), audit, issues, notes)


class CleaningTests(unittest.TestCase):
    def test_excursion_step_scope_excludes_other_loops(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-2-01", "4-2-02"],
                            "defect_density": ["1", "2", "3", "4"],
                            "equipment_1_2": ["ET1", "ET2", "ET1", "ET2"],
                            "equipment_3_4": ["CV1", "CV2", "CV1", "CV2"]})
        cfg = config(raw); cfg["include_steps"] = ["1_2"]
        X, *_ = features(raw, cfg)
        self.assertIn("equipment_1_2", X)
        self.assertNotIn("equipment_3_4", X)

    def test_slots_aliases_and_equipment_preservation(self):
        raw = pd.DataFrame({"WaferID": ["4-123-01", "4-123-02", "4-123-03", "4-123-04"],
                            "defect_density": ["1", "2", "3", "4"],
                            "boatslot_4074_5440": ["001", "099", "X", "0"],
                            "proc_seq_4074_5440": ["001", "002", "003", "004"],
                            "equipment_4070_5440": ["CV0001", "CV0002", "CV0001", "CV0002"]})
        cfg = config(raw)
        d, _, _ = w.clean(raw, cfg)
        self.assertEqual(list(d.boatslot_4074_5440[:2]), [1, 99])
        self.assertTrue(d.boatslot_4074_5440[2:].isna().all())
        self.assertEqual(d.equipment_4070_5440.iloc[0], "CV0001")
        for alias in ["procseq_1_2", "proc_seq_1_2", "process_sequence_1_2"]:
            self.assertEqual(w.infer_column(alias, pd.Series(["1"]), cfg)["role"], "sequence")

    def test_override_mapping_invalid_and_zero_target(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-1-03"],
                            "defect_density": ["0", "1", "2"],
                            "boatslot_1_2": ["slot 001", "BAD", "100"]})
        cfg = config(raw)
        cfg["columns"]["boatslot_1_2"].update(value_map={"slot 001": "1"}, maximum=99)
        d, _, issues = w.clean(raw, cfg)
        self.assertTrue(np.isnan(d.defect_density.iloc[0]))
        self.assertEqual(d.boatslot_1_2.iloc[0], 1)
        self.assertEqual(sum(i["count"] for i in issues), 2)
        cfg["target_zero_is_missing"] = False
        d, _, _ = w.clean(raw, cfg)
        self.assertEqual(d.defect_density.iloc[0], 0)

    def test_sorter_whole_step_and_proxy_exclusion(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-2-01", "4-2-02"],
                            "defect_density": ["1", "3", "1", "3"],
                            "equipment_1_2": ["ST0001", "X", "ST0002", "X"],
                            "boatslot_1_2": ["1", "2", "3", "4"],
                            "procseq_1_2": ["1", "2", "1", "2"],
                            "equipment_3_4": ["ET1", "ET2", "ET1", "ET2"]})
        X, _, _, _, audit, _, _ = features(raw)
        self.assertFalse(any("_1_2" in c for c in X))
        self.assertIn("equipment_3_4", X)
        self.assertEqual(next(r["status"] for r in audit if r["column"] == "equipment_1_2"), "excluded_sorter_step")

    def test_missing_targets_are_not_imputed(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-1-03", "4-1-04"],
                            "defect_density": ["1", "X", "", "3"],
                            "pressure_1_2": ["1", "2", "3", "4"]})
        X, y, meta, *_ = features(raw)
        self.assertEqual(len(X), 2)
        self.assertEqual(list(y), [1, 3])
        self.assertEqual(list(meta.wafer), ["4-1-01", "4-1-04"])

    def test_numeric_equipment_is_categorical(self):
        cfg = config(pd.DataFrame({"WaferID": ["4-1-01"], "defect_density": ["1"], "equipment_1_2": ["001"]}))
        self.assertEqual(cfg["columns"]["equipment_1_2"]["type"], "categorical")

    def test_new_schema_column_inferred_and_old_override_preserved(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02"], "defect_density": ["1", "2"], "boatslot_1_2": ["001", "002"]})
        cfg = config(raw)
        cfg["columns"]["boatslot_1_2"]["maximum"] = 99
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "cfg.json"
            w.write_json(p, cfg)
            raw["procseq_3_4"] = ["1", "2"]
            new = w.read_config(p, raw)
            self.assertEqual(new["columns"]["procseq_3_4"]["role"], "sequence")
            self.assertEqual(new["columns"]["boatslot_1_2"]["maximum"], 99)

    def test_sampling_is_metadata_and_sequence_uses_actual_total(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-2-01", "4-2-02"],
                            "defect_density": ["1", "2", "1", "3"],
                            "inspection_coverage": ["sampled", "sampled", "full", "full"],
                            "sampling_scheme": ["fixed", "fixed", "all", "all"],
                            "lot_size": ["25"] * 4, "procseq_1_2": ["2", "10", "5", "25"]})
        cfg = config(raw)
        cfg["sequence_groups"] = [{"sequence": "procseq_1_2", "total_column": "lot_size"}]
        X, _, meta, *_ = features(raw, cfg)
        self.assertNotIn("inspection_coverage", X)
        self.assertNotIn("sampling_scheme", X)
        self.assertNotIn("lot_size", X)
        self.assertAlmostEqual(X["procseq_1_2__position_fraction_actual_total"].iloc[1], 0.4)
        self.assertEqual(X["procseq_1_2__positions_from_end_actual_total"].iloc[-1], 0)
        summary = w.sampling_summary(meta, X)
        self.assertAlmostEqual(summary.measured_fraction.iloc[0], 2/25)


class TimingTests(unittest.TestCase):
    def test_zero_queue_valid_negative_and_future_excluded(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01", "4-1-02", "4-2-01", "4-2-02"],
                            "defect_density": ["1", "2", "3", "4"],
                            "start_time_1_2": ["2026-01-01T00:00:00Z"] * 4,
                            "end_time_3_4": ["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z", "2025-12-31T23:00:00Z", "2026-01-02T00:00:00Z"],
                            "inspection_time": ["2026-01-01T12:00:00Z"] * 4,
                            "pressure_3_4": ["1", "2", "3", "4"]})
        cfg = config(raw)
        cfg["timing_intervals"] = [{"name": "queue", "start": "start_time_1_2", "end": "end_time_3_4"}]
        X, *_ = features(raw, cfg)
        self.assertEqual(X.queue.iloc[0], 0)
        self.assertEqual(X.queue.iloc[1], 2)
        self.assertTrue(X.queue.iloc[2:].isna().all())
        self.assertTrue(np.isnan(X.pressure_3_4.iloc[3]))

    def test_ambiguous_datetime_needs_override(self):
        s = pd.Series(["10/05/2026 13:00:00"])
        self.assertTrue(w.parse_dates(s, {}).isna().all())
        self.assertTrue(w.parse_dates(s, {"datetime_format": "%m/%d/%Y %H:%M:%S"}).notna().all())


class LastEventTests(unittest.TestCase):
    def test_duplicate_without_time_rejected(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01"] * 2, "defect_density": ["1", "2"]})
        cfg = config(raw)
        data, _, _ = w.clean(raw, cfg)
        with self.assertRaisesRegex(ValueError, "Repeated WaferID"):
            w.resolve_last_events(data, cfg, [])

    def test_latest_snapshot_uses_timestamp_not_row_order(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01"] * 2, "defect_density": ["2", "1"],
                            "logout_time": ["2026-01-02T00:00:00Z", "2026-01-01T00:00:00Z"]})
        cfg = config(raw)
        cfg["row_event_time_column"] = "logout_time"
        data, _, _ = w.clean(raw, cfg)
        last = w.resolve_last_events(data, cfg, [])
        self.assertEqual(last.defect_density.iloc[0], 2)

    def test_per_step_last_event_before_inspection(self):
        # Repeated inspection outcome on separate event rows is valid if the outcome agrees.
        raw = pd.DataFrame({"WaferID": ["4-1-01"] * 3, "defect_density": ["2"] * 3,
                            "inspection_time": ["2026-01-02T00:00:00Z"] * 3,
                            "logout_time_1_2": ["2026-01-01T00:00:00Z", "2026-01-01T10:00:00Z", "2026-01-03T00:00:00Z"],
                            "equipment_1_2": ["OLD", "LAST", "FUTURE"]})
        cfg = config(raw)
        cfg["last_event_steps"] = [{"timestamp": "logout_time_1_2", "columns": ["equipment_1_2"]}]
        data, _, _ = w.clean(raw, cfg)
        last = w.resolve_last_events(data, cfg, [])
        self.assertEqual(last.equipment_1_2.iloc[0], "LAST")

    def test_conflicting_same_event_timestamp_rejected(self):
        raw = pd.DataFrame({"WaferID": ["4-1-01"] * 2, "defect_density": ["2", "3"],
                            "logout_time": ["2026-01-01T00:00:00Z"] * 2})
        cfg = config(raw)
        cfg["row_event_time_column"] = "logout_time"
        data, _, _ = w.clean(raw, cfg)
        with self.assertRaisesRegex(ValueError, "identical"):
            w.resolve_last_events(data, cfg, [])


class StatisticalTests(unittest.TestCase):
    def test_lot_confounded_equipment_has_no_within_lot_evidence(self):
        y = pd.Series([0.1] * 6 + [10] * 6)
        meta = pd.DataFrame({"lot": ["L1"]*6 + ["L2"]*6, "device": ["D1"]*12})
        exposed = np.array([False]*6 + [True]*6)
        self.assertEqual(w.lot_contrasts(y, meta, exposed, np.ones(12, bool)), {})

    def test_device_adjustment_removes_device_mixture_effect(self):
        y = pd.Series([1, 1, 9, 9])
        meta = pd.DataFrame({"lot": ["L1"]*4, "device": ["D1", "D1", "D2", "D2"]})
        exposed = np.array([True, False, True, False])
        result = w.lot_contrasts(y, meta, exposed, np.ones(4, bool))
        self.assertAlmostEqual(result["L1"], 0)

    def test_lots_have_equal_weight_not_wafer_pseudoreplication(self):
        y = pd.Series([1, 3] + [1, 1]*25)
        meta = pd.DataFrame({"lot": ["L1"]*2 + ["L2"]*50, "device": ["D1"]*52})
        exp = np.array([False, True] + [False, True]*25)
        effects = w.lot_contrasts(y, meta, exp, np.ones(52, bool))
        self.assertAlmostEqual(np.mean(list(effects.values())), (np.log(4)-np.log(2))/2)

    def test_signflip_resolution_and_multiple_testing(self):
        p = w.sign_flip_p({"a": 1, "b": 1, "c": 1}, np.random.default_rng(1))
        self.assertEqual(p, 0.25)
        q = w.bh_adjust([0.01, 0.04, None])
        self.assertAlmostEqual(q[0], 0.03)
        self.assertAlmostEqual(q[1], 0.06)
        self.assertIsNone(q[2])

    def test_pair_search_finds_pure_interaction_without_single_effect(self):
        rows = []
        for lot in range(12):
            for a in ["A", "B"]:
                for b in ["C", "D"]:
                    for rep in range(3):
                        rows.append((lot, a, b, 4.0 if (a == "A") == (b == "C") else 0.1))
        d = pd.DataFrame(rows, columns=["lot", "tool_a", "tool_b", "y"])
        X, y = d[["tool_a", "tool_b"]], d.y
        self.assertAlmostEqual(y[X.tool_a=="A"].mean(), y[X.tool_a=="B"].mean())
        self.assertAlmostEqual(y[X.tool_b=="C"].mean(), y[X.tool_b=="D"].mean())
        meta = pd.DataFrame({"lot": d.lot.astype(str), "device": "D1"})
        cfg = json.loads(json.dumps(w.DEFAULTS)); cfg["n_trees"] = 12
        model = w.make_model(X, cfg).fit(X, np.log1p(y))
        with redirect_stdout(io.StringIO()):
            found, stats = w.mine_candidates(X, y, meta, {"tool_a": "equipment", "tool_b": "equipment"}, model, cfg, [])
        self.assertEqual(stats["equipment_pairs_tested"], 4)
        pairs = [c for c in found if c["kind"] == "equipment_pair"]
        self.assertTrue(pairs)
        validated = w.validate_candidates(pairs, X, y, meta, cfg)
        self.assertTrue(any(c["validation"]["synergy_log_difference_in_differences"] > 0 for c in validated))

    def test_imputation_fit_only_on_training_data_unknown_category_supported(self):
        train = pd.DataFrame({"n": [1., 3., np.nan], "c": ["A", "B", "A"]})
        test = pd.DataFrame({"n": [1000., np.nan], "c": ["NEW", "NEW"]})
        prep = w.make_preprocessor(train).fit(train)
        transformed = prep.transform(test)
        self.assertEqual(transformed[1, 0], 2)
        self.assertEqual(len(w.encoded_descriptors(prep)), transformed.shape[1])


class EndToEndTests(unittest.TestCase):
    def test_ten_sampled_lots_work_and_explicit_validation_is_respected(self):
        rows = []
        for lot in range(10):
            for wafer in range(1, 7):
                rows.append({"WaferID": f"4-{100+lot}-{wafer:02}", "defect_density": 0.2 if wafer % 2 else 4,
                             "equipment_1_2": "ET1" if wafer % 2 else "ET2", "procseq_1_2": wafer,
                             "inspection_coverage": "sampled", "sampling_scheme": "fixed", "lot_size": 25})
        raw = pd.DataFrame(rows)
        cfg = config(raw.astype(str))
        cfg.update(n_trees=8, permutation_repeats=1, bootstrap_repeats=50, max_findings=6,
                   validation_lots=["4-107", "4-108", "4-109"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw.to_csv(root/"data.csv", index=False)
            w.write_json(root/"config.json", cfg)
            with redirect_stdout(io.StringIO()):
                summary, findings = w.run_analysis(root/"data.csv", root/"out", root/"config.json")
            self.assertEqual(summary["status"], "analysis_complete")
            self.assertEqual(summary["validation_lots"], cfg["validation_lots"])
            self.assertEqual(summary["wafers"], 60)
            coverage = pd.read_csv(root/"out"/"sampling_summary.csv")
            self.assertTrue((coverage.inspected_wafers == 6).all())
            self.assertTrue((coverage.measured_fraction == 6/25).all())
            self.assertTrue(all(c["status"] != "heldout_association_q_le_0.05" for c in findings))

    def test_tiny_input_produces_insufficient_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame({"WaferID": ["4-1-01", "4-1-02"], "defect_density": [1, 2], "procseq_1_2": [1, 2]}).to_csv(root/"small.csv", index=False)
            with redirect_stdout(io.StringIO()):
                summary, findings = w.run_analysis(root/"small.csv", root/"out")
            self.assertEqual(summary["status"], "insufficient_data")
            self.assertFalse(findings)
            self.assertIn("Insufficient data", (root/"out"/"report.html").read_text())

    def test_demo_holds_out_lots_and_recovers_pair_without_sorter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with redirect_stdout(io.StringIO()):
                w.generate_demo(root)
            cfg = json.loads((root/"demo_config.json").read_text())
            cfg.update(n_trees=20, permutation_repeats=1, bootstrap_repeats=200, max_findings=12)
            w.write_json(root/"demo_config.json", cfg)
            with redirect_stdout(io.StringIO()):
                summary, findings = w.run_analysis(root/"demo.csv", root/"out", root/"demo_config.json")
            self.assertEqual(summary["status"], "analysis_complete")
            self.assertEqual(len(summary["validation_lots"]), 7)
            self.assertTrue(set(summary["discovery_lots"]).isdisjoint(summary["validation_lots"]))
            self.assertLess(summary["holdout_regression"]["mae_log1p"], summary["holdout_regression"]["baseline_mae_log1p"])
            self.assertTrue(any(c["kind"] == "equipment_pair" and "ET1002" in c["rule"] and "CV2002" in c["rule"] for c in findings))
            frame = pd.read_csv(root/"out"/"cleaned_features.csv")
            self.assertFalse(any("4080_5440" in c for c in frame))
            predictions = pd.read_csv(root/"out"/"wafer_predictions.csv")
            self.assertTrue(predictions.loc[predictions["set"]=="discovery", "heldout_predicted_density"].isna().all())
            html = (root/"out"/"report.html").read_text()
            self.assertIn("data:image/png;base64", html)
            self.assertNotIn('src="http', html)
            self.assertTrue((root/"out"/"sampling_summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
