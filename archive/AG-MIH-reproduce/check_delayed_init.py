"""CUDA 检查：参数复制隔离、冻结和共同检查点随机状态恢复。"""
import argparse
import io
import random

import numpy as np
import torch

from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed
from agmih.gzsl_training import snapshot, state_digest, capture_rng, restore_rng


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = cuda_device(args.device)
    set_seed(2026)
    cfg = {"visual_dim": 8, "attributes": 4, "seen_classes": 3, "text_dim": 6,
           "bits": 4, "alpha": .5, "atanh_lambda": .01, "refinements": 4}
    model = AGMIH(cfg, torch.zeros(4, 4)).to(device)
    early = snapshot(model.streams[0])
    with torch.no_grad():
        model.streams[0].ath.layers[-1].weight.add_(0.1)
    aligned = snapshot(model.streams[0])
    assert state_digest(early) != state_digest(aligned)
    for source in (early, aligned):
        model.initialize_refinements(source)
        assert all(state_digest(s.state_dict()) == state_digest(source) for s in model.streams[1:])
        assert all(not p.requires_grad for s in model.streams[1:] for p in s.tta.parameters())
        assert state_digest(model.streams[0].state_dict()) == state_digest(aligned)
    with torch.no_grad():
        model.streams[1].ath.layers[-1].weight.add_(0.2)
    assert state_digest(model.streams[2].state_dict()) == state_digest(aligned)
    generator = torch.Generator().manual_seed(17)
    state = capture_rng(generator, device)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    def draws():
        return torch.rand(7, device=device), torch.randperm(17, generator=generator), np.random.rand(3), random.random()
    first = draws()
    restore_rng(state, generator, device)
    second = draws()
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert np.array_equal(first[2], second[2]) and first[3] == second[3]
    print("PASS: explicit source copying, no parameter aliasing, frozen TTA, safe checkpoint loading and exact RNG replay", device)


if __name__ == "__main__":
    main()
