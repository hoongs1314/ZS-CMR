from pathlib import Path

import numpy as np
import torch

from evaluation.api import write_json
from tools.quantization import ProductQuantizer
from tools.experiments.pq.evaluate import evaluate_adc


@torch.no_grad()
def score(head, features, rows, query, gallery, labels, seen, unseen, device, out, check=None, train=None):
    out = Path(out)
    out.mkdir()
    bits = head.project.out_features
    pq = ProductQuantizer(bits // 8)
    pq.codebooks = head.books.detach().cpu().numpy().astype(np.float64)
    np.save(out / "learned_books.npy", pq.codebooks)
    qi, gi = np.searchsorted(rows, query), np.searchsorted(rows, gallery)
    assert np.array_equal(rows[qi], query) and np.array_equal(rows[gi], gallery)
    metrics = {}
    for direction, a, b in (("I2T", "image", "text"), ("T2I", "text", "image")):
        def project(mod, indices):
            x = np.asarray(features[mod][indices])
            return head(torch.from_numpy(x).to(device)).cpu().numpy()

        q = project(a, qi)
        codes = np.concatenate([pq.encode(project(b, gi[i:i + 512])) for i in range(0, len(gi), 512)])
        if not np.isfinite(q).all() or np.unique(codes, axis=0).shape[0] < 2:
            raise ValueError("查询含非有限值或候选库量化码坍塌")
        np.savez(out / (direction + "_inputs.npz"), query_rows=query, query=q, gallery_rows=gallery, codes=codes)
        def measure(qmask, gmask, s, u):
            return evaluate_adc(pq, q[qmask], codes[gmask], labels[query[qmask]], labels[gallery[gmask]], s, u, device)

        full = slice(None)
        metrics[direction], per_query = measure(full, full, seen, unseen)
        if not all(np.isfinite(v).all() for v in per_query.values()):
            raise ValueError("非有限的评价指标")
        np.savez_compressed(out / (direction + "_per_query.npz"), rows=query, **per_query)
        if check is not None and bits == 32:
            qpure = ~labels[query][:, seen].any(1)
            gpure = ~labels[gallery][:, seen].any(1)
            extra = {"pure_only": measure(qpure, gpure, seen, unseen)[0],
                     "without_training_and_check": measure(full, ~np.isin(gallery, np.union1d(train, check)), seen, unseen)[0]}
            extra["per_unseen_class"] = {}
            for c in unseen:
                mask = labels[query, c].astype(bool)
                extra["per_unseen_class"][str(c)] = (measure(mask, full, seen, [c])[0]["unseen_semantics"]
                                                     if mask.any() else {"queries": 0, "map_all": None})
            write_json(out / (direction + "_supplement.json"), extra)
    write_json(out / "representation.json", {
        "complete": True, "representation": "pq_adc", "comparison_group": "PQ-ADC",
        "ranking": "squared_euclidean_adc_float64", "ties": "exact_score_tie_expectation",
        "hamming_main_table_eligible": False, "bits": bits,
        "gallery_bytes_per_item": bits // 8, "query_dtype": "float32",
        "query_bytes_per_item": bits * 4, "codebook_bytes": pq.codebooks.nbytes,
    })
    write_json(out / "directions.json", metrics)
    return metrics
