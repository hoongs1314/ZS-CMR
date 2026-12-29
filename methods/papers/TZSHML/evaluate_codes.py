"""调用已冻结的共同评分接口；0/1 -> +/-1 保证排序恰为汉明距离。"""
import argparse
import json
from pathlib import Path

import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    """将单折输出交给公共 v2 评分程序"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if cfg.get("protocol") != "v2":
        raise ValueError("请使用 v2 正式训练输出")
    subprocess.run([sys.executable, "-B", "-m", "tools.runtime.evaluate_hash",
                    "--method", "TZSHML", "--source", str(run / "codes.npz"), "--splits", cfg["splits"],
                    "--dataset", cfg["dataset"], "--fold", str(cfg["fold"]), "--seed", str(cfg["parameters"]["seed"]),
                    "--device", args.device, "--output", str(run / "evaluation")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
