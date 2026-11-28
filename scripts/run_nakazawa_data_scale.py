#!/usr/bin/env python3
"""Run the pre-registered Nakazawa training-data scale experiment."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.common import hash_file, read_json, save_csv, save_json

SEEDS = (2026, 2027, 2028)
RATIOS = ((1, 252), (2, 504), (5, 1260), (10, 2519), (20, 5039),
          (40, 10077), (60, 15116), (80, 20154), (100, 25193))
BASE_CONFIG = ROOT / "methods/nakazawa/config.json"
SPLIT_FILE = ROOT / "protocol/deduplicated/split.csv"


def read_train_groups():
    groups = {}
    with SPLIT_FILE.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train":
                groups.setdefault(row["label_signature"], []).append(int(row["sample_id"]))
    groups = {key: np.asarray(sorted(ids), dtype=np.int64) for key, ids in sorted(groups.items())}
    if sum(map(len, groups.values())) != 25193 or len(groups) != 37:
        raise ValueError("Unexpected frozen train split size or complete-combination taxonomy")
    return groups


def make_nested_subsets(groups, seed):
    labels = list(groups)
    rng = np.random.default_rng(seed)
    order = {label: rng.permutation(groups[label]) for label in labels}
    previous_counts = {label: 0 for label in labels}
    previous_ids = set()
    result = []
    for percent, target in RATIOS:
        ideals = {label: len(groups[label]) * percent / 100 for label in labels}
        floors = {label: int(np.floor(ideals[label])) for label in labels}
        counts = {label: max(previous_counts[label], 1, floors[label]) for label in labels}
        if sum(counts.values()) > target:
            raise ValueError(f"Minimum class coverage exceeds target at {percent}%")
        remaining = target - sum(counts.values())
        eligible = [label for label in labels
                    if counts[label] == floors[label] and counts[label] < len(groups[label])]
        eligible.sort(key=lambda item: (-(ideals[item] - floors[item]), labels.index(item)))
        for label in eligible[:remaining]:
            counts[label] += 1
        remaining -= min(remaining, len(eligible))
        while remaining:
            eligible = [label for label in labels if counts[label] < len(groups[label])]
            if not eligible:
                raise ValueError("Cannot allocate the requested training subset size")
            label = max(eligible, key=lambda item: (ideals[item] - counts[item], -labels.index(item)))
            counts[label] += 1
            remaining -= 1
        ids = np.sort(np.concatenate([order[label][:counts[label]] for label in labels]))
        current = set(ids.tolist())
        if len(ids) != target or not previous_ids.issubset(current):
            raise ValueError(f"Subset size/nesting check failed at {percent}%")
        result.append((percent, target, ids, counts))
        previous_counts, previous_ids = counts, current
    return result


def write_subset(path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id"])
        writer.writerows((int(sample_id),) for sample_id in ids)


def emit_event(root, event):
    event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(json.dumps(event, ensure_ascii=False), flush=True)


def run_logged(root, name, command):
    log = root / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    emit_event(root, {"stage": name, "status": "started", "command": command})
    with log.open("a", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        emit_event(root, {"stage": name, "status": "failed", "returncode": result.returncode,
                          "log": str(log.relative_to(ROOT))})
        raise subprocess.CalledProcessError(result.returncode, command)
    emit_event(root, {"stage": name, "status": "completed", "log": str(log.relative_to(ROOT))})


def run_evaluation(root, config_path, source_run, destination, split, rank_workers, device, cross=False):
    done = destination / "completed.json"
    if done.exists():
        emit_event(root, {"stage": "evaluation", "status": "already-completed",
                          "split": split, "output": str(destination.relative_to(ROOT))})
        return
    if destination.exists():
        raise FileExistsError(f"Incomplete evaluation directory exists; preserve it and use a new run root: {destination}")
    command = [sys.executable, "scripts/evaluate.py", "--config", str(config_path.relative_to(ROOT)),
               "--source-run", str(source_run.relative_to(ROOT)), "--output-dir", str(destination.relative_to(ROOT)),
               "--split", split, "--device", device, "--rank-workers", str(rank_workers),
               "--ks", "1", "5", "10", "20", "50", "100"]
    if cross:
        command.append("--exclude-exact")
    run_logged(root, f"eval_{split}_{'cross_' if cross else ''}{destination.parent.parent.name}_{destination.parent.name}",
               command)


def make_plan(root, groups, script_hash):
    plan = {"format_version": 1, "method": "Nakazawa CNN, supervised full-combination classification",
            "ratios_percent": [p for p, _ in RATIOS], "seeds": list(SEEDS),
            "train_samples": sum(map(len, groups.values())), "complete_label_combinations": len(groups),
            "primary_metric": "ordinary test exact Precision@10",
            "secondary_metrics": ["exact mAP@100", "ordinary Coverage-nDCG@10",
                                  "cross-combination Coverage-nDCG@10", "cross-combination FullCoverage Precision@10"],
            "training_rule": "fixed 10 epochs, Adam config, last epoch; no retrieval-based selection",
            "subset_rule": "stratified to frozen train class proportions with at least one sample per class; nested within seed",
            "split_sha256": hash_file(SPLIT_FILE), "base_config_sha256": hash_file(BASE_CONFIG),
            "script_sha256": script_hash,
            "test_protocol": "fixed full test query/gallery; test excluded from training/model selection",
            "status": "running"}
    return plan


def read_query_metric(path, metric):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            query_id = int(row["query_id"])
            label_signature = row.get("label_signature", "").strip()
            if not label_signature:
                label_signature = row["class_id"]
            raw_value = row.get(metric, "").strip()
            value = float(raw_value) if raw_value else float("nan")
            result[query_id] = (label_signature, value)
    return result


def paired_bootstrap(rows_by_seed, baseline, repetitions=2000, seed=20261128):
    seeds = sorted(rows_by_seed)
    queries = set(baseline)
    if any(set(rows_by_seed[s]) != queries for s in seeds):
        raise ValueError("Evaluation query identities differ across seeds or from baseline")
    for query_id in sorted(queries):
        signature = baseline[query_id][0]
        if any(rows_by_seed[s][query_id][0] != signature for s in seeds):
            raise ValueError("Query label signatures differ between paired rankings")
    queries = {query_id for query_id in queries
                if np.isfinite(baseline[query_id][1]) and
                all(np.isfinite(rows_by_seed[s][query_id][1]) for s in seeds)}
    if not queries:
        raise ValueError("No queries have defined metrics across all paired rankings")
    classes = {}
    for query_id in sorted(queries):
        signature, _ = baseline[query_id]
        classes.setdefault(signature, []).append(query_id)
    differences = [rows_by_seed[s][q][1] - baseline[q][1] for s in seeds for q in sorted(queries)]
    mean = float(np.mean(differences))
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=np.float64)
    for iteration in range(repetitions):
        sampled_seeds = rng.choice(seeds, len(seeds), replace=True)
        values = []
        for signature in sorted(classes):
            class_queries = classes[signature]
            sample = rng.choice(class_queries, len(class_queries), replace=True)
            for selected_seed in sampled_seeds:
                values.extend(rows_by_seed[int(selected_seed)][int(q)][1] - baseline[int(q)][1]
                              for q in sample)
        estimates[iteration] = np.mean(values)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return mean, float(low), float(high)


def summarize(root, main_exact, main_cross):
    baseline_exact = read_query_metric(main_exact, "Precision@10")
    baseline_cross = read_query_metric(main_cross, "Coverage-nDCG@10")
    rows = []
    for percent, target in RATIOS:
        exact, cross = {}, {}
        for seed in SEEDS:
            ratio_name = f"ratio_{percent:03d}pct"
            base = root / "evaluation" / f"seed_{seed}" / ratio_name
            exact[seed] = read_query_metric(base / "test" / "test" / "per_query.csv", "Precision@10")
            cross[seed] = read_query_metric(
                base / "cross_test" / "test" / "coverage_per_query.csv", "Coverage-nDCG@10")
        exact_delta = paired_bootstrap(exact, baseline_exact, seed=20261128 + percent)
        cross_delta = paired_bootstrap(cross, baseline_cross, seed=20262128 + percent)
        exact_values = [value for run in exact.values() for _, value in run.values()]
        exact_seed_means = [np.mean([value for _, value in run.values()]) for run in exact.values()]
        cross_queries = set(baseline_cross)
        cross_queries = {query_id for query_id in cross_queries
                         if np.isfinite(baseline_cross[query_id][1]) and
                         all(query_id in run and np.isfinite(run[query_id][1]) for run in cross.values())}
        cross_values = [cross[seed][query_id][1] for seed in SEEDS for query_id in sorted(cross_queries)]
        cross_seed_means = [np.mean([cross[seed][query_id][1] for query_id in sorted(cross_queries)])
                            for seed in SEEDS]
        rows.append({"ratio_percent": percent, "train_samples": target,
                     "cross_metric_query_count": len(cross_queries),
                     "exact_precision10_mean_percent": float(np.mean(exact_values) * 100),
                     "main_exact_precision10_percent": float(np.mean([v for _, v in baseline_exact.values()]) * 100),
                     "exact_delta_pp": exact_delta[0] * 100, "exact_delta_ci95_low_pp": exact_delta[1] * 100,
                     "exact_delta_ci95_high_pp": exact_delta[2] * 100,
                     "exact_between_seed_sd_pp": float(np.std(exact_seed_means, ddof=1) * 100),
                     "cross_ndcg10_mean_percent": float(np.mean(cross_values) * 100),
                     "main_cross_ndcg10_percent": float(np.mean(
                         [baseline_cross[q][1] for q in sorted(cross_queries)]) * 100),
                     "cross_ndcg10_delta_pp": cross_delta[0] * 100,
                     "cross_ndcg10_delta_ci95_low_pp": cross_delta[1] * 100,
                     "cross_ndcg10_delta_ci95_high_pp": cross_delta[2] * 100,
                     "cross_ndcg10_between_seed_sd_pp": float(np.std(cross_seed_means, ddof=1) * 100)})
    fields = list(rows[0])
    save_csv(root / "comparison.csv", rows, fields)
    save_json(root / "comparison.json", {"rows": rows, "bootstrap_repetitions": 2000,
                                         "paired_by_query": True, "stratified_by_label_signature": True,
                                         "seed_and_query_resampling": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, help="Fresh path below compared_methods/artifacts")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cuda:0", "cpu"))
    parser.add_argument("--rank-workers", type=int, default=8)
    parser.add_argument("--main-exact-per-query", required=True, type=Path)
    parser.add_argument("--main-cross-per-query", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.rank_workers < 1:
        parser.error("--rank-workers must be positive")
    root = Path(args.run_root)
    root = (root if root.is_absolute() else ROOT / root).resolve()
    if ROOT / "artifacts" not in root.parents:
        parser.error("--run-root must be a new directory below artifacts/")
    groups = read_train_groups()
    script_hash = hash_file(Path(__file__))
    plan_path = root / "experiment_plan.json"
    if root.exists() and not args.resume:
        parser.error(f"run root already exists; choose another or use --resume: {root}")
    root.mkdir(parents=True, exist_ok=args.resume)
    plan = make_plan(root, groups, script_hash)
    if plan_path.exists():
        existing = read_json(plan_path)
        if any(existing.get(key) != plan.get(key) for key in
               ("ratios_percent", "seeds", "split_sha256", "base_config_sha256", "script_sha256")):
            raise ValueError("Existing experiment plan does not match current inputs/code")
    else:
        save_json(plan_path, plan)
    subset_root = root / "subsets"
    config_root = root / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    source_config = read_json(BASE_CONFIG)
    prepared = {}
    subset_records = []
    for seed in SEEDS:
        previous = set()
        for percent, target, ids, counts in make_nested_subsets(groups, seed):
            ratio_name = f"ratio_{percent:03d}pct"
            subset_path = subset_root / f"seed_{seed}_{ratio_name}.csv"
            if subset_path.exists():
                with subset_path.open(newline="", encoding="utf-8-sig") as handle:
                    current_ids = {int(row["sample_id"]) for row in csv.DictReader(handle)}
                if current_ids != set(ids.tolist()):
                    raise ValueError(f"Existing subset differs; preserving it: {subset_path}")
            else:
                write_subset(subset_path, ids)
            for label, count in counts.items():
                subset_records.append({"seed": seed, "ratio_percent": percent, "train_samples": target,
                                       "label_signature": label, "class_population": len(groups[label]),
                                       "selected_samples": count})
            if not previous.issubset(set(ids.tolist())):
                raise ValueError("Generated subsets are not nested")
            previous = set(ids.tolist())
            config = dict(source_config)
            config["seed"] = seed
            config["training_subset_file"] = subset_path.relative_to(ROOT).as_posix()
            run_rel = (root / "runs" / f"seed_{seed}" / ratio_name).relative_to(ROOT)
            config["output_dir"] = run_rel.as_posix()
            config_path = config_root / f"seed_{seed}_{ratio_name}.json"
            if config_path.exists() and read_json(config_path) != config:
                raise ValueError(f"Existing config differs; preserving it: {config_path}")
            save_json(config_path, config)
            prepared[(seed, percent)] = (target, config_path, ROOT / run_rel)
    subset_manifest = root / "subset_manifest.csv"
    fields = ["seed", "ratio_percent", "train_samples", "label_signature",
              "class_population", "selected_samples"]
    if subset_manifest.exists():
        with subset_manifest.open(newline="", encoding="utf-8-sig") as handle:
            existing_rows = list(csv.DictReader(handle))
        if existing_rows != [{key: str(row[key]) for key in fields} for row in subset_records]:
            raise ValueError("Existing subset manifest differs; preserving it")
    else:
        save_csv(subset_manifest, subset_records, fields)

    for (seed, percent), (target, config_path, run_dir) in prepared.items():
        completion = run_dir / "training_complete.json"
        if completion.exists():
            record = read_json(completion)
            if record.get("epochs") == 10 and record.get("selection") == "last_epoch":
                emit_event(root, {"stage": "training", "status": "already-completed", "seed": seed,
                                  "ratio_percent": percent, "samples": target})
                continue
            raise ValueError(f"Unexpected completion record; preserving run: {run_dir}")
        command = [sys.executable, "methods/nakazawa/nakazawa.py", "--config",
                   str(config_path.relative_to(ROOT)), "--stage", "train", "--device", args.device]
        if (run_dir / "checkpoint_last.pt").exists():
            command.append("--resume")
        run_logged(root, f"train_seed_{seed}_ratio_{percent:03d}pct", command)

    for (seed, percent), (_, config_path, run_dir) in prepared.items():
        ratio_name = f"ratio_{percent:03d}pct"
        base = root / "evaluation" / f"seed_{seed}" / ratio_name
        run_evaluation(root, config_path, run_dir, base / "valid", "valid", args.rank_workers, args.device)
        run_evaluation(root, config_path, run_dir, base / "test", "test", args.rank_workers, args.device)
        run_evaluation(root, config_path, run_dir, base / "cross_test", "test", args.rank_workers,
                       args.device, cross=True)

    summarize(root, args.main_exact_per_query.resolve(), args.main_cross_per_query.resolve())
    plan["status"] = "completed"
    plan["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    plan["comparison_sha256"] = hash_file(root / "comparison.csv")
    save_json(plan_path, plan)
    emit_event(root, {"stage": "experiment", "status": "completed", "run_root": str(root),
                      "comparison": str((root / "comparison.csv").relative_to(ROOT))})


if __name__ == "__main__":
    main()
