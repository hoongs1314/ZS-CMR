"""同一检查点输出 PQ-ADC 主结果和严格二值码的汉明结果。"""
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.feature_io import positions, write_json
from evaluation.metrics.hashing import evaluate_direction_v11
from evaluation.supplement import evaluate_supplement
from tools.experiments.posthoc.features import pack
from tools.experiments.pq.evaluate import evaluate_adc
from tools.quantization import ProductQuantizer

DIRECTIONS = (("I2T", "image", "text"), ("T2I", "text", "image"))


def search_timing(pq, queries, gallery, binary_q=None, binary_g=None):
    """同一批已编码查询，在同一 CPU 上计全库距离和完整排序，排除指标计算。"""
    indices = np.linspace(0, len(queries) - 1, min(32, len(queries)), dtype=int)
    distance = {"adc": lambda j: pq.adc(queries[j:j + 1], gallery)[0]}
    if binary_q is not None:
        lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
        binary_q, binary_g = pack(binary_q), pack(binary_g)
        distance["hamming"] = lambda j: lut[binary_g ^ binary_q[j]].sum(1)
    seconds = {}
    for name, calc in distance.items():
        np.argsort(calc(indices[0]), kind="stable")
        start = perf_counter()
        for j in indices:
            np.argsort(calc(j), kind="stable")
        seconds[name] = perf_counter() - start
    return dict(queries=len(indices), gallery=len(gallery), device="cpu",
                scope="preencoded exhaustive distance and full stable sort", seconds=seconds)


@torch.no_grad()
def score(head, features, rows, query, gallery, labels, seen, unseen, device, out,
          check=None, train=None, hamming_out=None):
    out = Path(out)
    out.mkdir()
    bits = head.bits
    pq = ProductQuantizer(bits // 8)
    pq.codebooks = head.books.detach().cpu().numpy().astype(np.float64)
    np.save(out / "learned_books.npy", pq.codebooks)
    qi, gi = positions(rows, query), positions(rows, gallery)
    adc_features, binary_features = {}, {}
    books_used, hash_stats, timing = {}, {}, {}
    if hamming_out is not None:
        hamming_out = Path(hamming_out)
        hamming_out.mkdir()

    def project(modality, index):
        x = torch.from_numpy(features[modality][index]).to(device)
        z = head(x).cpu().numpy()
        if not np.isfinite(z).all():
            raise FloatingPointError("旋转后的坐标含非有限值")
        return z

    for direction, a, b in DIRECTIONS:
        q = project(a, qi)
        compact, binary = [], []
        for start in range(0, len(gi), 512):
            z = project(b, gi[start:start + 512])
            compact.append(pq.encode(z))
            if hamming_out is not None:
                binary.append(np.where(z >= 0, 1, -1).astype(np.int8))
        codes = np.concatenate(compact)
        adc_features["query_" + a], adc_features["gallery_" + b] = q, codes
        books_used[b] = [int(np.unique(block).size) for block in codes.T]
        if max(books_used[b]) == 1:
            raise ValueError("候选库 PQ 编码全部相同")
        np.savez(out / (direction + "_inputs.npz"), query_rows=query, query=q, gallery_rows=gallery, codes=codes)
        if hamming_out is not None:
            bq = np.where(q >= 0, 1, -1).astype(np.int8)
            bg = np.concatenate(binary)
            binary_features["query_" + a], binary_features["gallery_" + b] = bq, bg
            p = (bg > 0).mean(0)
            hash_stats[b] = dict(positive_fraction_per_bit=p.tolist(),
                                 constant_bits=int(((p == 0) | (p == 1)).sum()))
            if bits == 32:
                timing[direction] = search_timing(pq, q, codes, bq, bg)
        elif bits == 32 and check is not None:
            timing[direction] = search_timing(pq, q, codes)

    split = check
    if bits == 32 and check is not None:
        indices = positions(rows, split["excluded"])
        for modality in ("image","text"):
            values = np.concatenate([project(modality,indices[i:i+512]) for i in range(0,len(indices),512)])
            adc_features["excluded_"+modality] = values
            if hamming_out is not None:
                binary_features["excluded_"+modality] = np.where(values>=0,1,-1).astype(np.int8)
    adc_identity = dict(representation="pq_adc", comparison_group="PQ-ADC", hamming_main_table_eligible=False,
                        ranking="squared_euclidean_adc_float64", query_bytes_per_item=bits * 4,
                        codebook_bytes=pq.codebooks.nbytes, occupied_centroids_per_subspace=books_used)
    methods = [(out, partial(evaluate_adc, pq), adc_features, adc_identity)]
    if hamming_out is not None:
        np.savez_compressed(hamming_out / "codes_packed.npz", bits=bits, query_rows=query, gallery_rows=gallery,
                            **{k: pack(v) for k, v in binary_features.items()})
        binary_identity = dict(representation="binary_hamming", comparison_group="pure_hamming",
                               hamming_main_table_eligible=True, ranking="Hamming", bitorder="little",
                               query_bytes_per_item=bits // 8, codebook_bytes=0, gallery_bits=hash_stats)
        methods.append((hamming_out, evaluate_direction_v11, binary_features, binary_identity))
    all_metrics = {}
    for path, scorer, data, identity in methods:
        metrics = {}
        start = perf_counter()
        for direction, a, b in DIRECTIONS:
            result, per_query = scorer(data["query_" + a], data["gallery_" + b],
                                       labels[query], labels[gallery], seen, unseen, device)
            if not all(np.isfinite(v).all() for v in per_query.values()):
                raise FloatingPointError("逐查询评分出现非有限值")
            metrics[direction] = result
            np.savez_compressed(path / (direction + "_per_query.npz"), rows=query, **per_query)
        if bits == 32 and check is not None:
            evaluate_supplement(data, labels, split, check, scorer, device, path / "supplement")
        write_json(path / "directions.json", metrics)
        write_json(path / "representation.json", dict(identity, complete=True, bits=bits,
                   ties="exact_score_tie_expectation", gallery_bytes_per_item=bits // 8,
                   evaluation_wall_seconds=perf_counter() - start))
        all_metrics[identity["representation"]] = metrics
    if timing:
        write_json(out / "search_timing.json", timing)
    return all_metrics["pq_adc"]
