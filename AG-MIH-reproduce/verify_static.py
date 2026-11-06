"""静态语法及固定索引检查，不导入模型和 CUDA 依赖。"""
import argparse
import ast
import json
from pathlib import Path

from agmih.gzsl_protocol import DATASETS, load_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    scripts = list(root.rglob("*.py"))
    for path in scripts:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 10))
    for path in (root / "configs").glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    print(f"Python 3.10 syntax: {len(scripts)} files; JSON: parsed")
    if args.splits_root:
        for dataset in DATASETS:
            for fold in (1, 2, 3):
                bundle = load_protocol(dataset, args.splits_root / dataset, fold)
                print(json.dumps({"dataset": dataset, "fold": fold,
                    "counts": {k: len(bundle["split"][k]) for k in ("train", "query", "gallery", "query_unseen_only", "query_mixed")}}))


if __name__ == "__main__":
    main()
