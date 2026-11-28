#!/usr/bin/env python3
"""Evaluate a validation-selected Nakazawa checkpoint on both frozen test protocols."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime
from itertools import groupby
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared import common, coverage_metrics, exact_metrics, evaluation
from shared.common import hash_file, read_json, save_json, signature
from shared.cross_combination import CrossCombinationPool
from shared.evaluation_adapters import RankingResult


class HammingRanker:
    """Rank the complete ordinary gallery using packed binary codes and formal tie keys."""
    def __init__(self, ids, codes):
        self.ids = np.asarray(ids)
        self.packed = np.packbits(codes, axis=1)
        self.bit_counts = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
        if not np.all(np.diff(self.ids) > 0):
            raise ValueError("Expected the frozen gallery in ascending source-ID order")

    def rank(self, query, candidates):
        rows = np.searchsorted(self.ids, candidates)
        q = np.searchsorted(self.ids, query)
        counts = self.bit_counts[self.packed[rows] ^ self.packed[q]].sum(axis=1, dtype=np.int32)
        order = np.lexsort((candidates, exact_metrics.tie_keys(query, candidates, 2026), counts))
        return RankingResult(candidates[order], -counts[order], scored_count=len(rows), eligible_count=len(rows))


def selected_source(config_path, source):
    original = common.load_config(config_path, require_ks=False)
    config = common.load_config(source / "resolved_config.json", require_ks=False)
    rec = read_json(source / "training_complete.json")
    manifest = read_json(source / "run_manifest.json")
    if (original["method"] != "nakazawa" or config["method"] != "nakazawa" or config.get("smoke")
            or Path(config["output_dir"]) != source or rec.get("test_processed") is not False
            or rec.get("validation_used_to_select") is not True
            or rec["selection"] != "max_valid_exact_precision_at_10"):
        raise ValueError("Expected a completed, validation-selected Nakazawa training run")
    orig_settings = evaluation._settings(original).copy()
    orig_settings.pop("early_stopping", None)
    train_settings = evaluation._settings(config).copy()
    rule = train_settings.pop("early_stopping")
    payload = {k: manifest[k] for k in ("format_version", "settings", "sources", "code")}
    if (rule["selection"] != rec["selection"] or orig_settings != train_settings
            or manifest["settings"] != evaluation._settings(config)
            or not evaluation._source_hashes(original) == evaluation._source_hashes(config) == manifest["sources"]
            or not signature(payload) == manifest["signature"] == rec["run_signature"]
            or any(hash_file(ROOT / name) != digest for name, digest in manifest["code"].items())):
        raise ValueError("Configuration, protocol, or training source code differs from the bound run")
    files = ["training_complete.json", "run_identity.json", "run_manifest.json", "resolved_config.json",
             "training_history.csv", "checkpoint_best.pt"]
    digests = {name: hash_file(source / name) for name in files}
    if (digests["checkpoint_best.pt"] != rec["checkpoint_sha256"]
            or digests["training_history.csv"] != rec["history_sha256"]):
        raise ValueError("Selected checkpoint or training history changed")
    with (source / "training_history.csv").open(newline="") as handle:
        history = list(csv.DictReader(handle))
    winner = max(history, key=lambda row: int(row["valid_top10_hits"]))
    if (int(winner["epoch"]) != rec["best_epoch"] or int(winner["valid_top10_hits"]) != rec["best_hits"]
            or rec["best_valid_precision10"] != rec["best_hits"] / 5000):
        raise ValueError("Selected epoch or validation P@10 differs from the recorded selection rule")
    return config, rec, digests


def check_completed(folder, request):
    marker = read_json(folder / "completed.json")
    manifest = read_json(folder / "evaluation_manifest.json")
    content = {k: v for k, v in manifest.items() if k != "signature"}
    if (content["request_signature"] != request or not manifest["signature"] == signature(content)
            == marker["evaluation_signature"] or marker.get("smoke") is not False
            or marker.get("test_evaluated") is not True or marker.get("num_queries") != 7199):
        raise ValueError(f"Different or incomplete evaluation in {folder}")
    required = {"run_identity.json", "evaluation_manifest.json", "test/method.json", "test/rankings.csv",
                "test/coverage_metrics.json", "test/coverage_per_query.csv", "test/coverage_per_class.csv"}
    if manifest["exact_reports"]:
        required.update(("test/metrics.json", "test/per_query.csv", "test/per_class.csv"))
    if not required.issubset(marker["files"]):
        raise ValueError(f"Missing required output bindings: {folder}")
    for name, digest in marker["files"].items():
        if hash_file(folder / name) != digest:
            raise ValueError(f"Completed evaluation file changed: {folder / name}")


def bounded_rankings(path):
    with path.open(newline="") as handle:
        for q, rows in groupby(csv.DictReader(handle), key=lambda r: int(r["query_id"])):
            yield q, np.fromiter((int(row["candidate_id"]) for row in rows), dtype=np.int64)


def test_selected(args):
    import torch
    from methods.nakazawa import nakazawa as nk

    source = (ROOT / args.source_run).resolve()
    output = (ROOT / args.output_dir).resolve()
    if (ROOT / "artifacts" not in output.parents or source == output or source in output.parents
            or output in source.parents):
        raise ValueError("Evaluation output must be separate from training, under artifacts")
    config, training, inputs = selected_source(args.config, source)
    code = {str(path.relative_to(ROOT)): hash_file(path) for path in
            [Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in
                  (nk, common, exact_metrics, coverage_metrics, evaluation)),
             ROOT / "shared/cross_combination.py", ROOT / "shared/evaluation_adapters.py",
             common.PROTOCOL_SOURCE, common.RETRIEVAL_SOURCE]}
    ks = list(exact_metrics.DEFAULT_KS)
    with common.file_lock(output / ".evaluation.lock"), ExitStack() as stack:
        requests, staging = {}, {}
        for mode in ("test", "cross_test"):
            requests[mode] = signature({"inputs": inputs, "mode": mode, "ks": ks, "code": code})
            if (output / mode).exists():
                check_completed(output / mode, requests[mode])
                continue
            temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output, prefix=f".{mode}-")))
            folder = temp / mode
            (folder / "test").mkdir(parents=True)
            now = datetime.now(ZoneInfo("Asia/Shanghai"))
            key = f"nakazawa_es100_seed{training['seed']}_ratio{training['ratio_percent']:03d}_{mode}"
            save_json(folder / "run_identity.json", {"schema_version": 1, "key": key, "split": "test",
                      "started_at": now.isoformat(timespec="seconds"),
                      "run_id": now.strftime("%Y%m%dT%H%M%S%z") + "__" + key})
            staging[mode] = folder
        if not staging:
            return
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output, prefix=".protocol-")))
        data_config = {**config, "output_dir": str(work), "cache_dir": str(source.parent / "_data")}
        bundle = common.prepare_data(data_config)
        base = common.make_retrieval_pool(bundle, data_config, "test")
        if (len(base) != 7199 or base.candidates_per_query != 7198 or len(bundle.train_ids) != training["train_samples"]
                or bundle.signature != training["data_signature"]):
            raise ValueError("Formal test or training data identities differ")
        cross = CrossCombinationPool(base, bundle.labels) if "cross_test" in staging else None
        device = common.get_device(args.device)
        torch.set_num_threads(config.get("torch_threads", 4))
        common.seed_everything(config["seed"])
        model = nk.NakazawaCNN(len(bundle.class_signatures), config.get("parameters")).to(device)
        best = nk._load_checkpoint(source / "checkpoint_best.pt", bundle, config)
        if (best["epoch"] != training["best_epoch"] or best["valid_top10_hits"] != training["best_hits"]
                or best["selection"] != training["selection"] or best["run_id"] != training["run_id"]):
            raise ValueError("Selected checkpoint metadata differs from its completion record")
        model.load_state_dict(best["model"])
        del best
        _, codes = nk.encode_maps(model, bundle.maps, base.gallery, device=device,
                                  batch_size=config.get("inference_batch_size", 8))
        del model
        ranker = HammingRanker(base.gallery, codes)
        with ExitStack() as streams:
            writers = {}
            for mode, folder in staging.items():
                handle = streams.enter_context((folder / "test/rankings.csv").open("x", newline=""))
                writers[mode] = csv.writer(handle)
                writers[mode].writerow(("query_id", "rank", "candidate_id", "score", "coarse_distance"))
            for q, _, ranking, _ in evaluation.iter_ranked_queries(ranker, base.items(), args.rank_workers):
                for mode, writer in writers.items():
                    keep = (bundle.class_ids[ranking.ids] != bundle.class_ids[q] if mode == "cross_test"
                            else slice(None))
                    ids, scores = ranking.ids[keep][:max(ks)], ranking.scores[keep][:max(ks)]
                    writer.writerows((q, pos, int(c), int(v), "") for pos, (c, v) in enumerate(zip(ids, scores), 1))
        for mode, folder in staging.items():
            dest = folder / "test"
            is_cross = mode == "cross_test"
            pool = cross if is_cross else base
            meta = {"method": "nakazawa", "variant": "global", "tie_seed": 2026, "tie_policy": evaluation.TIE_POLICY,
                    "retrieval_protocol_signature": pool.protocol_signature, "ranking_limit": max(ks), "smoke": False,
                    **({"derived_protocol": cross.metadata} if is_cross else {})}
            shutil.copytree(work / "protocol", folder / "protocol")
            if is_cross:
                common.save_csv(folder / "protocol/cross_combination_candidates.csv", cross.audit, list(cross.audit[0]))
            identity = read_json(folder / "run_identity.json")
            method = {"model_selection": training["selection"], "best_epoch": training["best_epoch"],
                      "best_valid_precision10": training["best_valid_precision10"], "validation_used_to_select": True,
                      "checkpoint_sha256": training["checkpoint_sha256"], "training_run_id": training["run_id"]}
            payload = {**identity, **meta, "request_signature": requests[mode], "code": code, "ks": ks,
                       "training_source": {"path": str(source), "files": inputs, **method}, "exact_reports": not is_cross,
                       "coverage_reports": True, "query_count": len(pool), "gallery_count": len(pool.gallery),
                       "candidate_rule": cross.metadata["candidate_rule"] if is_cross else "all_gallery_except_query",
                       "data_signature": bundle.signature}
            sig = signature(payload)
            save_json(folder / "evaluation_manifest.json", {**payload, "signature": sig})
            save_json(dest / "method.json", {**method, "method": "nakazawa", "distance": "binary Hamming count"})
            details = {**meta, "evaluation_signature": sig}
            ranking_path = dest / "rankings.csv"
            if not is_cross:
                result = exact_metrics.evaluate_rankings(
                    bundle, pool, bounded_rankings(ranking_path), ks, dest, "test", details)
                if any(result["metric_query_counts"][name] != 7199 for name in ("Precision@10", "mAP@100")):
                    raise ValueError("Unexpected exact metric query denominators")
            result = coverage_metrics.evaluate_rankings_file(bundle, pool, ranking_path, ks, dest,
                                                             split_name="test", metadata=details)
            counts = result["metric_query_counts"]
            if (result["num_queries"] != 7199 or counts["Coverage-nDCG@10"] != (7000 if is_cross else 7199)
                    or counts["FullCoveragePrecision@10"] != 7199):
                raise ValueError("Unexpected exact/coverage query denominators")
            if any(hash_file(source / name) != value for name, value in inputs.items()):
                raise ValueError("Training files changed while evaluating")
            files = {str(path.relative_to(folder)): hash_file(path) for path in folder.rglob("*") if path.is_file()}
            save_json(folder / "completed.json", {"evaluation_signature": sig, "split": "test", "num_queries": len(pool),
                      "test_evaluated": True, "smoke": False, "files": files})
            folder.rename(output / mode)
            print(f"Completed {output / mode}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Original subset JSON or continuation resolved_config.json")
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rank-workers", type=int, default=2)
    test_selected(parser.parse_args())
