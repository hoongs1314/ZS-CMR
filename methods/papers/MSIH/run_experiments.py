"""顺序运行 MSIH 的 3 数据集 × 3 折 × 5 位数实验。"""
import os, sys
from pathlib import Path as _RuntimePath
sys.path.insert(0, str(next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())))
from tools.runtime.config import settings, dataset_paths
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shlex
import signal
import statistics
import subprocess
import sys
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parent
DATASETS = ("mirflickr", "nuswide", "coco2017")
BITS = (8, 16, 32, 64, 128)
METRICS = ("overall", "seen_semantics", "unseen_semantics", "pure_seen", "pure_unseen", "mixed")


def jobs():
    return [(dataset, fold, bits) for dataset in DATASETS for fold in (1, 2, 3) for bits in BITS]


def job_name(job):
    dataset, fold, bits = job
    return f"{dataset}_fold{fold}_{bits}bit"


def epochs(job):
    return 100 if job[0] == "coco2017" else 10


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(args, job):
    dataset, fold, _ = job
    split = args.splits_root / f"{dataset}_splits"
    return {"metadata": sha(args.features_root / f"{dataset}_clip_heads" / "metadata.json"),
            "fold": sha(split / f"fold_{fold}.npz"), "labels": sha(split / "labels_task.npy")}


def command(args, job, mode="train", resume=False):
    dataset, fold, bits = job
    cmd = [sys.executable, "-B", "-u", str(PROJECT / "main_gzsl.py"),
           "--mode", mode,
           "--features", str(args.features_root / f"{dataset}_clip_heads"),
           "--splits", str(args.splits_root / f"{dataset}_splits"),
           "--output", str(args.output / job_name(job)),
           "--fold", str(fold), "--bits", str(bits),
           "--device", settings()["device"], "--epochs", str(epochs(job)),
           "--seed", "2024", "--batch-size", "128", "--eval-batch-size", "256", "--workers", "0"]
    return cmd + (["--resume"] if resume else [])


def complete(directory, job, expected):
    """成功必须有完整产物、正确轮次/数据指纹和有效的全部评价项。"""
    try:
        run = read_json(directory / "run.json")
        result = read_json(directory / "metrics.json")
        if any(not (directory / name).is_file() or (directory / name).stat().st_size == 0
               for name in ("last.pt", "hash_codes.npz")):
            return False
        if (result["fingerprint"] != expected or run["fingerprint"] != expected
                or result["fold"] != job[1] or run["fold"] != job[1]
                or result["bits"] != job[2] or run["config"]["CODE_LEN"] != job[2]
                or result["epoch"] != epochs(job) or run["config"]["EPOCHS_SELECT"] != epochs(job)
                or run["seed"] != 2024 or result["topk"] != 50):
            return False
        for direction in ("I2T", "T2I"):
            groups = result[direction]
            for name in METRICS:
                entry = groups[name]
                count, value = entry["queries"], entry["map"]
                if not isinstance(count, int) or not 0 <= entry["zero_positive_queries"] <= count <= 4000:
                    return False
                if count == 0:
                    if value is not None:
                        return False
                elif not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    return False
            n = {name: groups[name]["queries"] for name in METRICS}
            if (n["overall"] != 4000 or n["pure_seen"] != 2000 or n["unseen_semantics"] != 2000
                    or n["pure_unseen"] + n["mixed"] != 2000
                    or n["seen_semantics"] != 2000 + n["mixed"]):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(output, finished):
    rows, grouped = [], {}
    for job in finished:
        result = read_json(output / job_name(job) / "metrics.json")
        dataset, fold, bits = job
        for direction in ("I2T", "T2I"):
            for metric in METRICS:
                entry = result[direction][metric]
                rows.append({"dataset": dataset, "fold": fold, "bits": bits, "epoch": result["epoch"],
                             "direction": direction, "metric": metric, **entry})
                grouped.setdefault((dataset, bits, direction, metric), []).append(entry["map"])
    summaries = []
    for (dataset, bits, direction, metric), values in grouped.items():
        valid = [value for value in values if value is not None]
        summaries.append({"dataset": dataset, "bits": bits, "direction": direction, "metric": metric,
                          "completed_folds": len(values), "valid_folds": len(valid),
                          "mean": statistics.mean(valid) if valid else None,
                          "std": statistics.stdev(valid) if len(valid) > 1 else None})
    write_csv(output / "results.csv", rows,
              ["dataset", "fold", "bits", "epoch", "direction", "metric", "map", "queries", "zero_positive_queries"])
    write_csv(output / "summary.csv", summaries,
              ["dataset", "bits", "direction", "metric", "completed_folds", "valid_folds", "mean", "std"])


def run_command(cmd, log_path):
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {shlex.join(cmd)}\n")
        log.flush()
        child = subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            child.wait()
            log.write("Interrupted\n")
            raise
        log.write(f"Exit code: {code}\n")
        return code


def run_jobs(args, selected, expected, runner=run_command):
    finished, failed = [], []
    progress = {"status": "running", "total": len(selected), "completed": [], "failed": [], "current": None}

    def save():
        progress["completed"] = [job_name(job) for job in finished]
        progress["failed"] = failed
        write_json(args.output / "progress.json", progress)
        summarize(args.output, finished)

    try:
        for index, job in enumerate(selected, 1):
            name = job_name(job)
            directory = args.output / name
            if complete(directory, job, expected[name]):
                finished.append(job)
                print(f"[{index}/{len(selected)}] SKIP {name}", flush=True)
                save()
                continue
            directory.mkdir(parents=True, exist_ok=True)
            resume = (directory / "last.pt").exists() or (directory / "run.json").exists()
            progress["current"] = name
            save()
            print(f"[{index}/{len(selected)}] {'RESUME' if resume else 'START'} {name}", flush=True)
            code = runner(command(args, job, resume=resume), directory / "console.log")
            if code == 0 and complete(directory, job, expected[name]):
                finished.append(job)
                print(f"DONE {name}", flush=True)
            else:
                failed.append({"job": name, "exit_code": code, "log": str(directory / "console.log")})
                print(f"FAILED {name}; see {directory / 'console.log'}", flush=True)
            save()
    except KeyboardInterrupt:
        progress["status"] = "interrupted"
        save()
        return 130
    progress["current"] = None
    progress["status"] = "complete" if not failed else "failed"
    save()
    print(f"Completed {len(finished)}/{len(selected)}, failed {len(failed)}; {args.output / 'summary.csv'}", flush=True)
    return 1 if failed else 0


def manifest(args, expected):
    source_names = ["main_gzsl.py", "gzsl_data.py", "gzsl_metrics.py",
                    "models/model_head_select_g.py", "models/transformer.py",
                    "trainer/trainer_g_folder.py", "trainer/base_trainer_generalization_folder.py",
                    "dataset/dataset.py", "dataset/load_data.py", "mtils/utils.py"]
    return {"version": 1, "features_root": str(args.features_root), "splits_root": str(args.splits_root),
            "device": settings()["device"], "seed": 2024, "batch_size": 128,
            "epochs": {"mirflickr": 10, "nuswide": 10, "coco2017": 100},
            "source_sha256": {name: sha(PROJECT / name) for name in source_names},
            "inputs": expected, "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("torch", "numpy", "torch-kmeans", "transformers", "scikit-learn")}}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, default=(settings()['features']))
    parser.add_argument("--splits-root", type=Path, default=(settings()['processed']))
    parser.add_argument("--output", type=Path, default=PROJECT / "runs/full_experiment")
    parser.add_argument("--dry-run", action="store_true", help="Only print the 45 commands; write nothing")
    args = parser.parse_args()
    args.features_root = args.features_root.resolve()
    args.splits_root = args.splits_root.resolve()
    args.output = args.output.resolve()
    return args


def main():
    args = parse_args()
    selected = jobs()
    if args.dry_run:
        for job in selected:
            print(shlex.join(command(args, job)))
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    # 防止重复启动同一套实验；锁随进程结束自动释放。
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This experiment directory already has a running launcher")
        (args.output / "launcher.pid").write_text(str(os.getpid()) + "\n")
        expected = {job_name(job): fingerprint(args, job) for job in selected}
        plan = manifest(args, expected)
        plan_path = args.output / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("Code, environment or data changed; use a new --output directory")
        else:
            write_json(plan_path, plan)
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        # 先检查全部九折，避免训练中途才发现后面的数据缺失。
        for dataset in DATASETS:
            for fold in (1, 2, 3):
                job = (dataset, fold, 8)
                log = args.output / f"check_{dataset}_fold{fold}.log"
                print(f"CHECK {dataset} fold {fold}", flush=True)
                code = run_command(command(args, job, mode="check"), log)
                if code:
                    write_json(args.output / "progress.json", {"status": "preflight_failed", "log": str(log), "exit_code": code})
                    print(f"Preflight failed: {log}", flush=True)
                    return 1
        return run_jobs(args, selected, expected)


if __name__ == "__main__":
    raise SystemExit(main())
