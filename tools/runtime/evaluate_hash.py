"""原生哈希的统一评价：全库、四口径、精确并列及默认 32 bit 补充分析。"""
import argparse
from pathlib import Path

import numpy as np

from tools.runtime.config import MANIFEST_ID, PROTOCOL
from evaluation.api import ROOT, fixed_split, sha, positions, write_json
from evaluation.metrics.hashing import evaluate_direction_v11
from evaluation.supplement import load_checks, evaluate_supplement


MSIH_METHODS = (
    "MSIH", "MSIH-random-head", "MSIH-response-head",
    "MSIH-no-cross-mse", "MSIH-gan-add", "MSIH-gan-replace",
)


def load_codes(source, split, method):
    if method == 'ZSDH_ACC':
        from scipy.io import loadmat
        data = loadmat(source)
    else:
        with np.load(source, allow_pickle=False) as z:
            data = dict(z)
    result = {}
    signed = method in (*MSIH_METHODS, 'ZSDH_ACC')
    if method in MSIH_METHODS:
        if "fold" not in data or "dataset" not in data:
            raise ValueError("缺少正式折身份")
        from tools.runtime.config import split_dir
        ds = str(data["dataset"])
        _, expected = fixed_split(split_dir(ds), ds, int(data["fold"]))
        if not np.array_equal(expected["unseen_columns"],split["unseen_columns"]) or not np.array_equal(expected["train"],split["train"]):
            raise ValueError("编码与正式折身份不一致")
        if str(data.get("manifest_id")) != MANIFEST_ID or str(data.get("stage")) != "formal":
            raise ValueError(f"仅接受 {PROTOCOL} 正式码")
        if str(data.get("protocol", PROTOCOL)) != PROTOCOL or int(data.get("seed", 2026)) != 2026:
            raise ValueError("编码协议或种子不符")
    subsets = ["query", "gallery"]
    if "excluded_rows" in data:
        subsets.append("excluded")
    for subset in subsets:
        rows = np.asarray(data[subset + '_rows']).ravel()
        wanted = split[subset]
        if len(rows) != len(wanted) or len(np.unique(rows)) != len(rows):
            raise ValueError('编码行数/唯一性与固定划分不符')
        index = positions(rows, wanted)
        for mod in ('image', 'text'):
            key = subset + '_' + mod
            value = np.asarray(data[key + ('_codes' if method == 'ZSDH_ACC' else '')])
            domain = (-1, 1) if signed else (0, 1)
            if value.ndim != 2 or value.shape[0] != len(rows) or not np.isin(value, domain).all():
                raise ValueError('非法二值码: ' + key)
            # TZSHML 的 0/1 转成 +/-1，使内积排名等价于汉明距离。
            result[key] = value[index] if signed else 2 * value[index].astype(np.int16) - 1
    if len({x.shape[1] for x in result.values()}) != 1:
        raise ValueError('图文码长不一致')
    return result


def main():
    import torch
    p = argparse.ArgumentParser()
    for k in ('source', 'splits', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--method', choices=(*MSIH_METHODS, 'TZSHML', 'ZSDH_ACC'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.seed != 2026:
        p.error("正式评分种子必须为 2026")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    labels, split = fixed_split(a.splits, a.dataset, a.fold)
    codes = load_codes(a.source, split, a.method)
    bits = codes['query_image'].shape[1]
    if PROTOCOL == "v2" and bits == 32 and 'excluded_image' not in codes:
        raise ValueError("v2 补评需要 excluded 样本的独立编码")
    files = [a.source, a.splits / f'fold_{a.fold}.npz', a.splits / 'labels_task.npy', a.splits / 'classes.json',
             Path(__file__), ROOT / 'evaluation/metrics/hashing.py', ROOT / 'evaluation/supplement.py',
             ROOT / '零样本跨模态检索固定实验指导方案.md']
    if PROTOCOL == "v1":
        files.append(ROOT / "docs/configuration/protocol_v1.md")
    checks = None
    if bits == 32:
        checks, check_file = load_checks(a.dataset, a.fold, labels, split)
        files.append(check_file)
    hashes = {str(x): sha(x) for x in files}
    a.output.mkdir(parents=True, exist_ok=False)
    record = dict(method=a.method, dataset=a.dataset, fold=a.fold, seed=a.seed, bits=bits, protocol=PROTOCOL, manifest_id=MANIFEST_ID,
                  representation='binary_hamming', ties='exact Hamming ties; expected AP',
                  input_sha256=hashes, complete=False, main_complete=False, directions={},
                  supplementary=dict(status='pending' if bits == 32 else 'not_required_at_this_code_length'))
    write_json(a.output / 'results.json', record)
    for direction, qm, gm in (('I2T', 'image', 'text'), ('T2I', 'text', 'image')):
        metrics, arrays = evaluate_direction_v11(codes['query_' + qm], codes['gallery_' + gm],
            labels[split['query']], labels[split['gallery']], split['seen_columns'], split['unseen_columns'], a.device)
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError('逐查询评分出现非有限值')
        record['directions'][direction] = metrics
        np.savez_compressed(a.output / (direction + '_per_query.npz'), query_rows=split['query'],
                            gallery_rows=split['gallery'], **arrays)
        write_json(a.output / 'results.json', record)
    record['main_complete'] = True
    write_json(a.output / 'results.json', record)
    if bits == 32:
        evaluate_supplement(codes, labels, split, checks, evaluate_direction_v11, a.device, a.output / 'supplement')
        record['supplementary'] = dict(status='complete', results='supplement/results.json')
    if any(sha(x) != h for x, h in hashes.items()):
        raise ValueError('评价期间输入变化')
    record['complete'] = True
    write_json(a.output / 'results.json', record)


if __name__ == '__main__':
    main()
