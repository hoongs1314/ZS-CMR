"""逐折串行启动独立训练与评价；默认只打印命令，显式 --execute 才运行。"""
import argparse
from pathlib import Path
import subprocess
import sys

from agmih.gzsl_protocol import read_json, save_json
from summarize_gzsl import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=("nuswide", "coco2017", "mirflickr"))
    parser.add_argument("--config", default="configs/gzsl.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    paths = read_json(args.paths)
    item = paths["datasets"][args.dataset]
    common = ["--base", item["base"], "--splits", item["splits"],
              "--text-features", item["text_features"], "--image-root", item["image_root"], "--device", args.device]
    reports = []
    if args.execute:
        args.output.mkdir(parents=True, exist_ok=False)
    for fold in (1, 2, 3):
        run = args.output / f"fold_{fold}"
        commands = [
            [sys.executable, "-u", "train_gzsl.py", "--dataset", args.dataset, "--fold", str(fold),
             "--config", args.config, "--seed", str(args.seed), "--output", str(run),
             "--backbone-weights", paths["inception_weights"], *common],
            [sys.executable, "-u", "evaluate_gzsl.py", "--checkpoint", str(run / "last.pt"),
             "--output", str(run / "evaluation"), "--protocol", "unified", "--topk", "50", *common]]
        for phase, command in zip(("train", "evaluate"), commands):
            print(subprocess.list2cmdline(command), flush=True)
            if args.execute:
                with (args.output / f"fold_{fold}_{phase}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        reports.append(run / "evaluation" / "metrics.json")
    if args.execute:
        save_json(args.output / "summary.json", summarize(reports))


if __name__ == "__main__":
    main()
