#!/usr/bin/env python3
"""Continue a frozen 10-epoch Nakazawa run, selecting by fixed validation ELM P@10."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methods.nakazawa import nakazawa as nk
from scripts import nakazawa_valid_monitor
from shared import exact_metrics
from shared.common import (ensure_run, file_lock, get_device, hash_file, load_config, prepare_data,
                           read_json, save_csv, save_json, seed_everything)
from shared.evaluation import verify_source_run

SELECTION = "max_valid_exact_precision_at_10"
START = 10
SIZES = {5039: 20, 6298: 25, 7558: 30}


def utc8_now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def restore_rng(state, device):
    if state["training_device_type"] != device.type:
        raise ValueError("The device type must match the original optimizer/dropout state")
    torch.set_rng_state(state["torch_rng_state"])
    if device.type == "cuda":
        # Upstream data-scale runs trained on logical GPU 0. Use its stream even
        # when continuing on a different logical index or with different visibility.
        stream = state.get("active_cuda_rng_state")
        if stream is None:
            stream = state["cuda_rng_state"][0]
        torch.cuda.set_rng_state(stream, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps_rng_state"])


def export_best(path, model, epoch, hits, identity, run_signature, bundle):
    nk._torch_save(path, {
        "format_version": 1, "epoch": epoch, "model": model.state_dict(), "valid_top10_hits": hits,
        "run_signature": run_signature, "data_signature": bundle.signature,
        "class_signatures": bundle.class_signatures, "selection": SELECTION, **identity,
    })


def train(args):
    source = load_config(args.config, require_ks=False)
    source_dir = Path(source["output_dir"])
    output = (ROOT / args.output_dir).resolve()
    if (ROOT / "artifacts" not in output.parents or source_dir == output
            or source_dir in output.parents or output in source_dir.parents):
        raise ValueError("Choose a separate directory under artifacts for the continuation")
    if source["method"] != "nakazawa" or source.get("smoke") or not source.get("training_subset_file"):
        raise ValueError("Expected a formal supervised Nakazawa subset configuration")
    params = nk.training_parameters(source["training"])
    if (params["epochs"] != START or args.max_epochs <= START or args.max_epochs > 100
            or args.patience < 1):
        raise ValueError("Expected a 10-epoch source, a maximum of 11–100 epochs, and positive patience")
    source_info = verify_source_run(source)
    source_record = read_json(source_dir / "training_complete.json")
    source_path = source_dir / "checkpoint_last.pt"
    source_hash = hash_file(source_path)
    if (source_record["checkpoint_sha256"] != source_hash or source_record["epochs"] != START
            or source_record["selection"] != "last_epoch"
            or source_record["validation_used_to_select"] is not False or source_record["smoke"]):
        raise ValueError("Invalid source completion record or checkpoint hash")

    baseline_path = Path(args.baseline_valid_metrics).resolve() if args.baseline_valid_metrics else (
        source_dir.parents[2] / "evaluation" / source_dir.parent.name / source_dir.name
        / "valid" / "valid" / "metrics.json")
    baseline = read_json(baseline_path)
    if baseline["split"] != "valid" or baseline["num_queries"] != 500:
        raise ValueError("Expected the original ordinary validation report with 500 queries")
    rule = {"start_epoch": START, "max_epochs": args.max_epochs, "patience": args.patience,
            "selection": SELECTION, "tie_rule": "earliest epoch with maximum top-10 exact hit total",
            "source_run_signature": source_info["base_signature"], "source_checkpoint_sha256": source_hash,
            "original_valid_report_sha256": hash_file(baseline_path),
            "post_hoc_training_length_sensitivity": True}
    config = {**source, "output_dir": str(output), "early_stopping": rule, "device": args.device}
    config.pop("cache_dir", None)  # Prepare derived inputs in the new experiment only.
    files = [Path(nk.__file__), Path(exact_metrics.__file__), Path(nakazawa_valid_monitor.__file__), Path(__file__)]
    run_signature = ensure_run(config, files)
    with file_lock(output / ".training.lock"):
        identity_file = output / "run_identity.json"
        if not identity_file.exists():
            now = utc8_now()
            run_id = now.strftime("%Y%m%dT%H%M%S%z") + f"__nakazawa_early_stop_seed{source['seed']}_{source_dir.name}"
            save_json(identity_file, {"run_id": run_id, "started_at": now.isoformat(timespec="seconds")})
        identity = read_json(identity_file)
        best_path, last_path = output / "checkpoint_best.pt", output / "checkpoint_last.pt"
        complete = output / "training_complete.json"
        if complete.exists():
            record = read_json(complete)
            for path, key in ((best_path, "checkpoint_sha256"), (last_path, "last_checkpoint_sha256"),
                              (output / "training_history.csv", "history_sha256")):
                if hash_file(path) != record[key]:
                    raise ValueError(f"Completed artifact changed: {path}")
            if record["run_signature"] != run_signature:
                raise ValueError("Completed run signature differs")
            return record

        bundle = prepare_data(config)
        if (len(bundle.train_ids) not in SIZES or len(bundle.valid_ids) != 3599
                or len(bundle.reserved_ids) != 7199 or source["seed"] not in (2026, 2027, 2028)
                or source_record["final_epoch"]["train_samples"] != len(bundle.train_ids)
                or source_record["final_epoch"]["valid_samples"] != len(bundle.valid_ids)):
            raise ValueError("Unexpected formal subset, held-out population, or seed")
        device = get_device(args.device)
        torch.set_num_threads(int(source.get("torch_threads", 4)))
        seed_everything(source["seed"])
        model = nk.NakazawaCNN(len(bundle.class_signatures), source.get("parameters")).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], betas=tuple(params["betas"]),
                                     eps=params["epsilon"], weight_decay=params["weight_decay"])
        monitor = nakazawa_valid_monitor.NakazawaValidMonitor(bundle, config)

        resuming = last_path.exists()
        state = nk._load_checkpoint(last_path if resuming else source_path, bundle, config if resuming else source)
        epoch = state["epoch"]
        if not resuming and epoch != START:
            raise ValueError("The source checkpoint must be exactly epoch 10")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state, device)
        history = state["history"] if resuming else []
        best_epoch = state["best_epoch"] if resuming else START
        best_hits = state["best_hits"] if resuming else -1
        del state
        if resuming:
            # last is committed before best. Repair the selected export if the
            # previous process exited between these two atomic file replacements.
            if epoch == best_epoch:
                export_best(best_path, model, epoch, best_hits, identity, run_signature, bundle)
            else:
                selected = nk._load_checkpoint(best_path, bundle, config)
                if selected["epoch"] != best_epoch or selected["valid_top10_hits"] != best_hits:
                    raise ValueError("Selected checkpoint does not match the saved training state")
                del selected

        while not history or (epoch < args.max_epochs and epoch - best_epoch < args.patience):
            if not history:
                initial = source_record["final_epoch"]
                measurements = {k: v for k, v in initial.items() if k.startswith("train_")}
            else:
                epoch += 1
                loader = nk._loader(bundle, bundle.train_ids, source, params["batch_size"], shuffle=True, epoch=epoch)
                train_stats = nk.classification_epoch(model, loader, device, optimizer=optimizer,
                                                      micro_batch_size=params["micro_batch_size"])
                measurements = {f"train_{k}": v for k, v in train_stats.items()}
            valid = monitor.score(model, device)
            hits = valid["valid_top10_hits"]
            if epoch == START and hits != round(5000 * baseline["metrics"]["Precision@10"]):
                raise ValueError(f"Epoch 10 differs from original valid P@10: {hits} / 5000")
            if hits > best_hits:
                best_hits, best_epoch = hits, epoch
            row = {"epoch": epoch, **measurements, **valid, "best_epoch": best_epoch,
                   "best_hits": best_hits, "epochs_without_improvement": epoch - best_epoch}
            history.append(row)
            nk._torch_save(last_path, {
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "training_device_type": device.type, "torch_rng_state": torch.get_rng_state(),
                "active_cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "mps_rng_state": torch.mps.get_rng_state() if device.type == "mps" else None,
                "history": history, "best_epoch": best_epoch, "best_hits": best_hits,
                "data_signature": bundle.signature, "class_signatures": bundle.class_signatures,
                "run_signature": run_signature, **identity,
            })
            if best_epoch == epoch:
                export_best(best_path, model, epoch, hits, identity, run_signature, bundle)
            save_csv(output / "training_history.csv", history, list(history[0]))
            print(json.dumps(row), flush=True)
        # Also materialize the last authoritative history row after an interrupted write.
        save_csv(output / "training_history.csv", history, list(history[0]))
        result = {
            **identity, "completed_at": utc8_now().isoformat(timespec="seconds"),
            "seed": source["seed"], "ratio_percent": SIZES[len(bundle.train_ids)], "train_samples": len(bundle.train_ids),
            "epoch": epoch, "stop_epoch": epoch, "best_epoch": best_epoch, "best_hits": best_hits,
            "best_valid_precision10": best_hits / 5000, "valid_queries": 500,
            "reason": "patience" if epoch - best_epoch >= args.patience else "max_epochs",
            "selection": SELECTION, "validation_used_to_select": True, "test_processed": False,
            "max_epochs": args.max_epochs, "patience": args.patience, "first_monitored_epoch": START,
            "run_signature": run_signature, "data_signature": bundle.signature,
            "source_run": str(source_dir), "source_checkpoint_sha256": source_hash,
            "checkpoint": str(best_path), "checkpoint_sha256": hash_file(best_path),
            "last_checkpoint_sha256": hash_file(last_path), "history_sha256": hash_file(output / "training_history.csv"),
        }
        save_json(complete, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Original 10-epoch subset configuration")
    parser.add_argument("--output-dir", required=True, help="Isolated continuation directory under artifacts")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--baseline-valid-metrics", help="Original ordinary valid metrics.json; inferred by default")
    print(json.dumps(train(parser.parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
