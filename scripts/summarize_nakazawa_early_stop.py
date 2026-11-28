#!/usr/bin/env python3
"""Summarize paired final-test measurements for the Nakazawa early-stopping runs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.common import hash_file, read_json, save_json
from scripts.run_nakazawa_data_scale import SEEDS

# (Protocol, aggregate metric, corresponding per-query column, eligible query count).
METRICS = (
    ("test", "Precision@10", "Precision@10", 7199),
    ("test", "mAP@100", "AP@100", 7199),
    ("test", "Coverage-nDCG@10", "Coverage-nDCG@10", 7199),
    ("cross_test", "Coverage-nDCG@10", "Coverage-nDCG@10", 7000),
    ("cross_test", "FullCoveragePrecision@10", "FullCoveragePrecision@10", 7199),
)
BOOTSTRAP_SEEDS = {"test/Precision@10": 20261128, "cross_test/Coverage-nDCG@10": 20262128}


def query_table(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["query_id"]))
    ids = np.array([int(row["query_id"]) for row in rows])
    if len(ids) != 7199 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Test report does not have 7,199 unique queries: {path}")
    labels = np.array([row["label_signature"] for row in rows])
    values = {name: np.array([float(row[name]) if row[name] else np.nan for row in rows])
              for name in columns}
    return ids, labels, values


def check_evaluation(base, protocol, required, expected_checkpoint):
    done = read_json(base / "completed.json")
    manifest = read_json(base / "evaluation_manifest.json")
    if (done.get("test_evaluated") is not True or done.get("smoke") is not False
            or done["num_queries"] != 7199 or done["split"] != "test"
            or done["evaluation_signature"] != manifest["signature"]
            or manifest["method"] != "nakazawa" or manifest["exact_reports"] != (protocol == "test")):
        raise ValueError(f"Incompatible test evaluation: {base}")
    for name in (*required, "method.json"):
        location = f"test/{name}"
        if done["files"][location] != hash_file(base / location):
            raise ValueError(f"Evaluation receipt mismatch: {base / location}")
    if read_json(base / "test/method.json")["checkpoint_sha256"] != expected_checkpoint:
        raise ValueError(f"The selected checkpoint does not match the evaluated weights: {base}")


def collect_tables(ordinary, cross, *, evaluation=None, checkpoint=None):
    # The proposed method has a flat directory layout. compared_methods uses <evaluation>/test/.
    tables = {}
    for protocol, exact in (("test", True), ("test", False), ("cross_test", False)):
        folder = ordinary if protocol == "test" else cross
        fields = [(metric, column, n) for which, metric, column, n in METRICS
                  if which == protocol and metric.startswith(("Coverage", "FullCoverage")) != exact]
        prefix = "" if exact else "coverage_"
        report_name, query_name = f"{prefix}metrics.json", f"{prefix}per_query.csv"
        if evaluation is not None:
            check_evaluation(evaluation / protocol, protocol, [report_name, query_name], checkpoint)
        ids, labels, values = query_table(folder / query_name, [column for _, column, _ in fields])
        report = read_json(folder / report_name)
        for metric, column, n in fields:
            x = values[column]
            if (np.isfinite(x).sum() != n or report["metric_query_counts"][metric] != n
                    or not np.isclose(np.nanmean(x), report["metrics"][metric], rtol=0, atol=1e-9)):
                raise ValueError(f"Metric denominator or aggregate differs from query data: {folder}, {metric}")
            tables[f"{protocol}/{metric}"] = ids, labels, x
    return tables


def paired_intervals(deltas, labels, seed):
    """Two paired contrasts, each resampling the same seed and within-stratum query draws."""
    strata = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    rng = np.random.default_rng(seed)
    estimates = np.empty((2000, 2))
    for i in range(len(estimates)):
        seeds = rng.integers(0, len(SEEDS), size=len(SEEDS))
        queries = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        estimates[i] = deltas[seeds].mean(axis=0)[queries].mean(axis=0)
    return (100 * np.quantile(estimates, [0.025, 0.975], axis=0)).T.tolist()


def summarize(args):
    main = collect_tables(args.main_exact_per_query.parent, args.main_cross_per_query.parent)
    results = {}
    for ratio, old_root in ((20, args.coarse_root), (25, args.refine_root), (30, args.refine_root)):
        new_runs, old_runs, rows = [], [], {}
        for seed in SEEDS:
            job = Path(f"seed_{seed}/ratio_{ratio:03d}pct")
            training = read_json(args.run_root / "runs" / job / "training_complete.json")
            old_training = read_json(old_root / "runs" / job / "training_complete.json")
            if training["source_checkpoint_sha256"] != old_training["checkpoint_sha256"]:
                raise ValueError(f"Historical checkpoint mismatch for {job}")
            rows[seed] = {k: training[k] for k in ("best_epoch", "stop_epoch", "best_hits",
                                                   "best_valid_precision10", "checkpoint_sha256")}
            rows[seed]["test_metrics"] = {}
            for model_root, outputs, weights in ((args.run_root, new_runs, training),
                                                 (old_root, old_runs, old_training)):
                base = model_root / "evaluation" / job
                outputs.append(collect_tables(base / "test/test", base / "cross_test/test",
                                              evaluation=base, checkpoint=weights["checkpoint_sha256"]))
        metrics = {}
        for metric, (ids, labels, proposed) in main.items():
            eligible = np.isfinite(proposed)
            for run in (*new_runs, *old_runs):
                q, strata, x = run[metric]
                if not (np.array_equal(ids, q) and np.array_equal(labels, strata)
                        and np.array_equal(eligible, np.isfinite(x))):
                    raise ValueError(f"Mismatched paired test queries or strata at {ratio}% {metric}")
            selected = np.stack([run[metric][2][eligible] for run in new_runs])
            old = np.stack([run[metric][2][eligible] for run in old_runs])
            current_pct = 100 * selected.mean(axis=1)
            epoch10_pct = 100 * old.mean(axis=1)
            for s, new_value, old_value in zip(SEEDS, current_pct, epoch10_pct):
                rows[s]["test_metrics"][metric] = {"selected_pct": new_value, "epoch10_pct": old_value,
                                                    "change_pp": new_value - old_value}
            proposed_pct = 100 * proposed[eligible].mean()
            result = {"n": int(eligible.sum()), "selected_mean_pct": current_pct.mean(),
                      "selected_between_seed_sd_pp": current_pct.std(ddof=1),
                      "epoch10_mean_pct": epoch10_pct.mean(), "proposed_pct": proposed_pct,
                      "change_from_epoch10_pp": np.mean(current_pct - epoch10_pct),
                      "difference_from_proposed_pp": current_pct.mean() - proposed_pct}
            if metric in BOOTSTRAP_SEEDS:
                deltas = np.stack([selected - proposed[eligible], selected - old], axis=2)
                ci_main, ci_old = paired_intervals(deltas, labels[eligible], BOOTSTRAP_SEEDS[metric] + ratio)
                result.update(difference_from_proposed_ci95_pp=ci_main, change_from_epoch10_ci95_pp=ci_old)
            metrics[metric] = result
        results[ratio] = {"metrics": metrics, "seeds": rows}
    return {"ratios": results, "bootstrap_repetitions": 2000,
            "intervals": "Pointwise paired test contrasts; resample the 3 training seeds and queries within each complete label combination. Proposed model is fixed.",
            "main_exact_per_query": str(args.main_exact_per_query), "main_cross_per_query": str(args.main_cross_per_query),
            "epoch10_run_roots": [str(args.coarse_root), str(args.refine_root)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--main-exact-per-query", type=Path, required=True)
    parser.add_argument("--main-cross-per-query", type=Path, required=True)
    parser.add_argument("--coarse-root", type=Path, default=ROOT / "artifacts/nakazawa_data_scale_20261128_v1")
    parser.add_argument("--refine-root", type=Path, default=ROOT / "artifacts/nakazawa_data_scale_20261128_refine_v1")
    args = parser.parse_args()
    if args.main_exact_per_query.name != "per_query.csv" or args.main_cross_per_query.name != "coverage_per_query.csv":
        parser.error("Pass the proposed model's ordinary per_query.csv and cross-test coverage_per_query.csv")
    data = summarize(args)
    destination = args.run_root / "early_stop_summary.json"
    save_json(destination, data)
    for ratio, result in data["ratios"].items():
        print(f"{ratio}%: {json.dumps(result['metrics']['test/Precision@10'])}")
    print(destination)


if __name__ == "__main__":
    main()
