"""共用属性/对齐前缀，仅比较细化初始化来源；固定轮数后分别评价。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from agmih.gzsl_protocol import read_json, save_json, digest
from run_all_gzsl import run_logged, now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.server.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/gzsl_delayed_short.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    paths = read_json(args.paths)
    item = paths["datasets"]["mirflickr"]
    common = ["--base", item["base"], "--splits", item["splits"], "--text-features", item["text_features"],
              "--image-root", item["image_root"], "--device", args.device, "--workers", "0"]
    train = [sys.executable, "-B", "-u", "train_gzsl.py", "--dataset", "mirflickr", "--fold", "1",
             "--config", str(args.config.resolve()), "--seed", "2026", "--backbone-weights", paths["inception_weights"], *common]
    shared = args.output / "shared"
    prefix = shared / "alignment.pt"
    commands = [("shared", [*train, "--output", str(shared), "--stop-after-alignment"])]
    for name, source in (("control", "attributes"), ("delayed", "aligned")):
        commands.append((name, [*train, "--resume-alignment", str(prefix), "--refinement-init", source,
                                "--output", str(args.output / name)]))
    for name in ("control", "delayed"):
        directory = args.output / name
        commands.append((name + "_evaluate", [sys.executable, "-B", "-u", "evaluate_gzsl.py",
            "--checkpoint", str(directory / "last.pt"), "--output", str(directory / "evaluation"),
            "--protocol", "unified", "--topk", "50", "--stream", "4", *common]))
    if not args.execute:
        for name, command in commands:
            print(name, subprocess.list2cmdline(command))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "started": now(), "device": args.device,
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "commands": commands, "steps": []}
    state_path = args.output / "comparison_run.json"
    save_json(state_path, manifest)
    try:
        for name, command in commands:
            code = run_logged(command, args.output / (name + ".log"))
            manifest["steps"].append({"name": name, "exit_code": code, "ended": now()})
            save_json(state_path, manifest)
            if code:
                raise RuntimeError(f"{name} 失败，退出码 {code}")
            if name == "delayed":
                initial = [read_json(args.output / branch / "initialization.json") for branch in ("control", "delayed")]
                epochs = [[json.loads(line) for line in (args.output / branch / "train.jsonl").read_text().splitlines()]
                          for branch in ("control", "delayed")]
                checks = {key: initial[0][key] == initial[1][key]
                          for key in ("base_sha256", "backbone_sha256", "rng_sha256")}
                checks.update(distinct_refinement_source=initial[0]["source_sha256"] != initial[1]["source_sha256"],
                    frozen_tta=all(item["refinement_tta_frozen"] for item in initial),
                    identical_training_order=[r["row_order_sha256"] for r in epochs[0]] == [r["row_order_sha256"] for r in epochs[1]],
                    identical_training_budget=[(r["epoch"], r["samples"], r["steps"], r["lr"]) for r in epochs[0]] ==
                                               [(r["epoch"], r["samples"], r["steps"], r["lr"]) for r in epochs[1]])
                signatures = [read_json(args.output / branch / "run.json") for branch in ("control", "delayed")]
                checks["same_prefix_checkpoint"] = all(s["alignment_checkpoint_sha256"] == digest(prefix) for s in signatures)
                save_json(args.output / "controlled_conditions.json", checks)
                if not all(checks.values()):
                    raise RuntimeError(f"对照条件核验失败：{checks}")
                print("CONTROLLED_CONDITIONS", json.dumps(checks), flush=True)
        summary = {"conditions": read_json(args.output / "controlled_conditions.json"),
                   "shared_checkpoint_sha256": digest(prefix), "branches": {}}
        config = read_json(args.config)
        for name in ("control", "delayed"):
            directory = args.output / name
            summary["branches"][name] = {
                "training_diagnostics_start": read_json(directory / "diagnostics_joint_start.json")["streams"],
                "training_diagnostics_end": read_json(directory / f"diagnostics_joint_epoch_{config['joint_epochs']}.json")["streams"],
                "evaluation": read_json(directory / "evaluation/metrics.json")["results"]}
        save_json(args.output / "comparison_summary.json", summary)
        manifest.update(status="completed", exit_code=0)
    except Exception as error:
        manifest.update(status="failed", error=str(error), exit_code=1)
        raise
    finally:
        manifest["ended"] = now()
        save_json(state_path, manifest)
        print("COMPARISON_EXIT_STATUS", manifest.get("exit_code", 1), flush=True)


if __name__ == "__main__":
    main()
