"""只读核验已有固定划分，不提取特征、不启动模型。"""
import argparse
import json
from pathlib import Path

from agmih.gzsl_protocol import DATASETS, load_protocol, load_base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    reports = []
    for fold in (1, 2, 3):
        bundle = load_protocol(args.dataset, args.splits, fold)
        if args.base is not None and fold == 1:
            samples, texts = load_base(args.base, bundle)
            print(f"Verified base samples={len(samples)}, text records={sum(map(len, texts.values()))}")
        reports.append({"fold": fold, "split_seed": bundle["split_seed"],
                        **{key: len(bundle["split"][key]) for key in ("train", "query", "gallery", "eligible")}})
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
