"""生成合成区域特征；仅数据生成在主机进行，网络训练与编码限定 CUDA。"""
import argparse
import json
from pathlib import Path

import numpy as np

from agmih.data import generate_simulation, validate_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/simulation.json")
    parser.add_argument("--output", default="data/simulation.npz")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"保留已有数据，请更换输出名：{output}")
    data = generate_simulation(cfg, args.seed)
    validate_data(data, cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    print(f"Synthetic data: {output}; train={len(data['train_labels'])}; gallery={len(data['gallery_labels'])}")


if __name__ == "__main__":
    main()
