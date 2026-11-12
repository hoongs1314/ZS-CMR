"""三数据集、九折串行训练；各阶段保留日志和退出状态，失败即停止。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

import numpy as np

from agmih.gzsl_protocol import read_json, save_json, digest
from summarize_gzsl import summarize

ROOT = Path(__file__).resolve().parent
DATASETS = ("mirflickr", "coco2017", "nuswide")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_logged(command, log_path):
    """子进程输出同时进入阶段日志和总日志；退出码不被输出转发掩盖。"""
    with log_path.open("x", encoding="utf-8") as log:
        def emit(line):
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        emit(f"START {now()}\nCOMMAND {shlex.join(command)}\n")
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1)
        emit(f"CHILD_PID {child.pid}\n")
        for line in child.stdout:
            emit(line)
        code = child.wait()
        emit(f"EXIT_STATUS {code} {now()}\n")
    return code


def fold_commands(args, paths, dataset, fold, stream):
    item = paths["datasets"][dataset]
    out = args.output / dataset / f"fold_{fold}"
    common = ["--base", item["base"], "--splits", item["splits"],
              "--text-features", item["text_features"], "--image-root", item["image_root"],
              "--device", args.device, "--workers", str(args.workers)]
    python = [sys.executable, "-X", "faulthandler", "-B", "-u"]
    return [
        ("train", [*python, "train_gzsl.py", "--dataset", dataset, "--fold", str(fold),
                   "--config", str(args.config), "--output", str(out), "--seed", str(args.seed),
                   "--backbone-weights", paths["inception_weights"], *common]),
        ("evaluate", [*python, "evaluate_gzsl.py", "--checkpoint", str(out / "last.pt"),
                      "--output", str(out / "evaluation"), "--protocol", "unified",
                      "--topk", "50", "--stream", str(stream), *common]),
    ]


def code_diagnostics(path):
    """只记录编码分布，不按查询效果调参或选择检查点。"""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in ("query_image_code_sums", "gallery_image_code_sums",
                     "query_text_codes", "gallery_text_codes"):
            values = archive[name]
            result[name] = {"samples": len(values), "bits_per_region": values.shape[1],
                            "unique_vectors": len(np.unique(values, axis=0)),
                            "constant_dimensions": int((values.max(0) == values.min(0)).sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.server.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gzsl.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--reuse-completed-from", type=Path, help="在新目录复用旧批次中已验收的完整折，不续写旧目录")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS), help="按指定顺序运行数据集；默认全部")
    parser.add_argument("--execute", action="store_true", help="缺省只预览，不训练")
    args = parser.parse_args()
    args.paths, args.config, args.output = args.paths.resolve(), args.config.resolve(), args.output.resolve()
    paths, config = read_json(args.paths), read_json(args.config)
    if not args.device.startswith("cuda:") or os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("请直接指定物理 CUDA 设备，禁止 CPU 或设备编号重映射")
    selected_datasets = list(dict.fromkeys(args.datasets))
    reused = {}
    if args.reuse_completed_from:
        source = args.reuse_completed_from.resolve()
        previous = read_json(source / "run_manifest.json")
        if previous["status"] != "failed":
            raise ValueError("只接受已明确失败、停止的源批次")
        if previous["config"] != config or previous["paths"] != paths or previous["training_seed"] != args.seed or previous["device"] != args.device:
            raise ValueError("恢复批次必须保持原配置、数据路径、种子和设备")
        for dataset in selected_datasets:
            for fold in (1, 2, 3):
                steps = [s for s in previous["steps"] if s["dataset"] == dataset and s["fold"] == fold]
                if len(steps) != 2 or any(s["status"] != "completed" or s["exit_code"] != 0 for s in steps):
                    continue
                directory = source / dataset / f"fold_{fold}"
                verified = read_json(directory / "evaluation/verification.json")
                metrics = read_json(directory / "evaluation/metrics.json")
                if not verified["passed"] or verified["dataset"] != dataset or verified["fold"] != fold:
                    raise ValueError("复用折缺少对应的通过验收记录")
                if verified["metrics_sha256"] != digest(directory / "evaluation/metrics.json") or verified["codes_and_ranks_sha256"] != digest(directory / "evaluation/codes_and_ranks.npz"):
                    raise ValueError("已验收结果被改变")
                if metrics["checkpoint_sha256"] != digest(directory / "last.pt") or metrics["signature"]["requested_config"] != config:
                    raise ValueError("复用检查点或训练配置不匹配")
                reused[(dataset, fold)] = (directory, steps)
    plan = []
    for dataset in selected_datasets:
        item = paths["datasets"][dataset]
        plan.append((dataset, None, "check_protocol", [sys.executable, "-B", "-u", "check_protocol.py",
                     "--dataset", dataset, "--base", item["base"], "--splits", item["splits"]]))
    for dataset in selected_datasets:
        for fold in (1, 2, 3):
            if (dataset, fold) in reused:
                continue
            plan.extend((dataset, fold, phase, command) for phase, command in
                        fold_commands(args, paths, dataset, fold, config["refinements"]))
    if not args.execute:
        for (dataset, fold), (directory, _) in reused.items():
            print("REUSE_VERIFIED", dataset, fold, directory)
        for dataset, fold, phase, command in plan:
            print(dataset, fold, phase, shlex.join(command))
        return 0

    args.output.mkdir(parents=True, exist_ok=False)
    logs = args.output / "logs"
    logs.mkdir()
    manifest = {"status": "running", "started": now(), "pid": os.getpid(),
                "command": sys.argv, "device": args.device, "python": sys.executable,
                "config": config, "paths": paths, "training_seed": args.seed, "datasets": selected_datasets,
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "config_sha256": digest(args.config), "steps": []}
    (args.output / "working_tree.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "HEAD", "--", "."], cwd=ROOT))
    (args.output / "git_status.txt").write_bytes(subprocess.check_output(
        ["git", "status", "--short", "--", "."], cwd=ROOT))
    manifest["reused_from"] = str(args.reuse_completed_from.resolve()) if args.reuse_completed_from else None
    for (dataset, fold), (directory, steps) in reused.items():
        destination = args.output / dataset / f"fold_{fold}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(directory, target_is_directory=True)
        manifest["steps"].extend({**step, "reused_from": str(directory)} for step in steps)
    state_path = args.output / "run_manifest.json"
    save_json(state_path, manifest)
    print("RUN_METADATA", json.dumps(manifest, ensure_ascii=False), flush=True)
    exit_code = 1
    try:
        for dataset, fold, phase, command in plan:
            label = f"{dataset}_fold{fold}_{phase}" if fold else f"{dataset}_{phase}"
            step = {"dataset": dataset, "fold": fold, "phase": phase, "command": command,
                    "log": str(logs / f"{label}.log"), "started": now(), "status": "running"}
            manifest["steps"].append(step)
            save_json(state_path, manifest)
            print(f"\n=== {label} ===", flush=True)
            code = run_logged(command, Path(step["log"]))
            step.update(ended=now(), exit_code=code, status="completed" if code == 0 else "failed")
            save_json(state_path, manifest)
            if code:
                exit_code = code if code > 0 else 128 - code
                raise RuntimeError(f"{label} 失败，退出码 {code}，后续任务未启动")
            if phase == "evaluate":
                directory = args.output / dataset / f"fold_{fold}"
                diagnostics = code_diagnostics(directory / "evaluation/codes_and_ranks.npz")
                save_json(directory / "evaluation/code_diagnostics.json", diagnostics)
                print("CODE_DIAGNOSTICS", json.dumps(diagnostics), flush=True)
                if fold == 3:
                    summary = summarize([args.output / dataset / f"fold_{i}/evaluation/metrics.json" for i in (1, 2, 3)])
                    save_json(args.output / dataset / "summary.json", summary)
                    print("THREE_FOLD_MEAN", dataset, json.dumps(summary["three_fold_mean"]), flush=True)
        for dataset in selected_datasets:
            summary_path = args.output / dataset / "summary.json"
            if not summary_path.exists():
                save_json(summary_path, summarize([args.output / dataset / f"fold_{i}/evaluation/metrics.json" for i in (1, 2, 3)]))
        save_json(args.output / "summary_all.json", {name: read_json(args.output / name / "summary.json") for name in selected_datasets})
        manifest["status"] = "completed"
        exit_code = 0
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error=str(error))
        if isinstance(error, KeyboardInterrupt):
            exit_code = 130
        traceback.print_exc()
    finally:
        manifest.update(ended=now(), exit_code=exit_code)
        save_json(state_path, manifest)
        print(f"SUITE_EXIT_STATUS {exit_code} {now()}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
