"""Schedule the extended 20/25/30 percent Nakazawa experiment on available CUDA devices."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TZ = dt.timezone(dt.timedelta(hours=8))
SEEDS = (2026, 2027, 2028)
RATIOS = (20, 25, 30)
MAIN = Path("../wbm-region-retrieval/results/20261124T093446+0800__cnn_rotation_fusion/evaluation/rotation")
COARSE = Path("artifacts/nakazawa_data_scale_20261128_v1")
REFINED = Path("artifacts/nakazawa_data_scale_20261128_refine_v1")
KEY = "nakazawa_label_budget_es100"

def now():
    return dt.datetime.now(TZ).replace(microsecond=0)

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)

def available_gpus():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
    return sorted(((int(i), int(m)) for i, m in (line.split(",") for line in raw.splitlines())),
                  key=lambda item: -item[1])

def commands(root, pct, seed):
    ratio = f"ratio_{pct:03}pct"
    old = COARSE if pct == 20 else REFINED
    config = old / "configs" / f"seed_{seed}_{ratio}.json"
    output = root / "runs" / f"seed_{seed}" / ratio
    eval_dir = root / "evaluation" / f"seed_{seed}" / ratio
    train = [sys.executable, "-u", "scripts/train_nakazawa_early_stop.py", "--config", str(config),
             "--output-dir", str(output), "--device", "cuda", "--max-epochs", "100", "--patience", "10"]
    evaluate = [sys.executable, "-u", "scripts/evaluate_nakazawa_early_stop.py", "--config", str(config),
                "--source-run", str(output), "--output-dir", str(eval_dir), "--device", "cuda"]
    return [(train, output / "training_complete.json"),
            (evaluate, [eval_dir / split / "completed.json" for split in ("test", "cross_test")])]

def schedule(root, free_mib):
    jobs = [(p, s) for s in SEEDS for p in RATIOS]
    events = root / "events.jsonl"
    def event(**fields):
        with events.open("a") as stream:
            print(json.dumps({"time": now().isoformat(), **fields}), file=stream)
        print(fields, flush=True)
    retry_after = {}
    free_since = {}
    active = {}
    failures = []
    while True:
        for gpu, (process, label, log, markers) in list(active.items()):
            ret = process.poll()
            if ret is None:
                continue
            del active[gpu]
            if ret == 0 and all(m.is_file() for m in markers):
                event(job=label, status="complete", gpu=gpu)
            elif any(x in log.read_text(errors="replace")[-12000:].lower() for x in
                     ("out of memory", "cudnn_status_alloc_failed", "cudaerroroutofmemory")):
                retry_after[gpu] = time.time()+90
                event(job=label, status="waiting_after_oom", gpu=gpu)
            else:
                failures.append(label)
                event(job=label, status="failed", gpu=gpu, log=str(log), exit_code=ret)
        if failures:
            if active:
                time.sleep(5)
                continue
            raise RuntimeError(f"Inspect job logs and resume: {failures}")
        busy = {label.split("/")[0] for _, label, _, _ in active.values()}
        pending=[]
        for pct, seed in jobs:
            key=f"seed_{seed}_ratio_{pct:03}pct"
            if key in busy:
                continue
            for stage, (cmd, paths) in zip(("train","test"), commands(root,pct,seed)):
                markers = paths if isinstance(paths,list) else [paths]
                if not all(m.is_file() for m in markers):
                    pending.append((key+"/"+stage, cmd, markers))
                    break
        if not pending and not active:
            break
        for gpu, mib in available_gpus() if pending else []:
            if gpu in active or mib < free_mib or retry_after.get(gpu,0) > time.time():
                free_since.pop(gpu, None)
                continue
            if time.monotonic() - free_since.setdefault(gpu, time.monotonic()) < 60:
                continue
            free_since.pop(gpu)
            label, cmd, markers=pending.pop(0)
            log=root/"logs"/(label.replace("/","_")+".log")
            env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"PYTHONUNBUFFERED":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"4"}
            with log.open("a") as stream:
                process=subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
            active[gpu]=(process,label,log,markers)
            event(job=label,status="started",gpu=gpu,pid=process.pid,command=cmd)
            if not pending:
                break
        time.sleep(8)
    cmd=[sys.executable, "-u", "scripts/summarize_nakazawa_early_stop.py", "--run-root", str(root),
         "--main-exact-per-query", str(MAIN/"test/add_a0p4_b0p15/per_query.csv"),
         "--main-cross-per-query", str(MAIN/"cross_test/add_a0p4_b0p15/coverage_per_query.csv")]
    with (root/"logs"/"summary.log").open("a") as stream:
        subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not (root/"early_stop_summary.json").is_file():
        raise RuntimeError("Missing summary")
    event(status="completed",run=str(root))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-root",type=Path)
    parser.add_argument("--minimum-free-mib",type=int,default=4096)
    args=parser.parse_args()
    os.chdir(ROOT)
    stamp=now()
    root=args.resume_root or Path("artifacts")/(stamp.strftime("%Y%m%dT%H%M%S%z")+"__"+KEY)
    if args.resume_root:
        if json.loads((root/"experiment_plan.json").read_text())["run_id"]!=root.name:
            raise ValueError("Run ID mismatch")
    else:
        root.mkdir(parents=False,exist_ok=False)
        (root/"logs").mkdir()
        save(root/"experiment_plan.json",{"run_id":root.name,"started_at":stamp.isoformat(),"ratios":RATIOS,"seeds":SEEDS,
             "source_runs":[str(COARSE),str(REFINED)],"initial_epoch":10,"max_epochs":100,"patience":10,
             "selection":"strictly greater exact top-10 hit count on fixed 500 validation queries; ties keep earliest from epoch 10",
             "posthoc":True,"test_role":"Evaluate selected checkpoints only, ordinary and excluded-exact galleries",
             "minimum_free_mib":args.minimum_free_mib})
    print(str(root.resolve()),flush=True)
    with (root/".scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        schedule(root,args.minimum_free_mib)

if __name__=="__main__":
    main()
