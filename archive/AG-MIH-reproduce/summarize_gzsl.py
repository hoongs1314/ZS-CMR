"""三折是不同未见类别分组；核对实验条件后做等权折均值。"""
import argparse
from pathlib import Path

import numpy as np

from agmih.gzsl_protocol import read_json, save_json, require


def summarize(paths):
    reports = [read_json(path) for path in paths]
    require(len(reports) == 3 and sorted(r["signature"]["fold"] for r in reports) == [1, 2, 3], "必须提供各不重复的第1/2/3折")
    reference = reports[0]
    for report in reports[1:]:
        require(report["evaluation"] == reference["evaluation"], "评价协议不一致，不能汇总")
        for key in ("dataset", "split_sha256", "feature_signature", "requested_config", "training_seed", "adaptation"):
            require(report["signature"][key] == reference["signature"][key], f"三折实验条件不一致：{key}")
    mean = {}
    for direction in ("I2T", "T2I"):
        mean[direction] = {}
        for name in reference["results"][direction]:
            values = [r["results"][direction][name] for r in reports]
            values = [v["map"] if isinstance(v, dict) else v for v in values]
            require(all(v is not None and np.isfinite(v) for v in values), f"指标缺失：{direction}/{name}")
            mean[direction][name] = float(np.mean(values))
    return {"dataset": reference["signature"]["dataset"], "evaluation": reference["evaluation"],
            "aggregation": "equal-weight mean over three held-out class groups; not three training seeds",
            "folds": sorted(reports, key=lambda r: r["signature"]["fold"]), "three_fold_mean": mean}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.metrics)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(result["three_fold_mean"])


if __name__ == "__main__":
    main()
