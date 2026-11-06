"""统一检索库、固定并列排序及协议规定的 MAP@50。"""
import numpy as np


def average_precision(relevant, ranked_indices, topk=50):
    """分母使用整个检索库的相关项数，零相关查询计为 0。"""
    hits = np.asarray(relevant, dtype=bool)[ranked_indices[:topk]]
    total = int(np.count_nonzero(relevant))
    if not total:
        return 0.0, True
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(np.sum(precision * hits) / min(total, topk)), False


def evaluate_direction(query_codes, gallery_codes, query_labels, gallery_labels,
                       seen_columns, unseen_columns, topk=50):
    """gallery 必须按全局行号升序；Hamming 距离并列时保持此顺序。"""
    query_codes = np.asarray(query_codes, dtype=np.float32)
    gallery_codes = np.asarray(gallery_codes, dtype=np.float32)
    ql, gl = np.asarray(query_labels, dtype=np.float32), np.asarray(gallery_labels, dtype=np.float32)
    seen = ql[:, seen_columns].any(axis=1)
    unseen = ql[:, unseen_columns].any(axis=1)
    buckets = {name: [] for name in ("overall", "seen_semantics", "unseen_semantics",
                                    "pure_seen", "pure_unseen", "mixed")}
    zero = dict.fromkeys(buckets, 0)
    for start in range(0, len(ql), 32):
        end = min(start + 32, len(ql))
        # +/-1 二值码的内积越大，Hamming 距离越小。
        scores = query_codes[start:end] @ gallery_codes.T
        ranking = np.argsort(-scores, axis=1, kind="stable")[:, :topk]
        for semantics, columns in (("overall", np.arange(ql.shape[1])),
                                   ("seen_semantics", seen_columns),
                                   ("unseen_semantics", unseen_columns)):
            relevant = ql[start:end][:, columns] @ gl[:, columns].T > 0
            for offset, row in enumerate(range(start, end)):
                if semantics == "seen_semantics" and not seen[row]:
                    continue
                if semantics == "unseen_semantics" and not unseen[row]:
                    continue
                ap, empty = average_precision(relevant[offset], ranking[offset], topk)
                buckets[semantics].append(ap)
                zero[semantics] += int(empty)
                if semantics == "overall":
                    group = "mixed" if seen[row] and unseen[row] else ("pure_unseen" if unseen[row] else "pure_seen")
                    buckets[group].append(ap)
                    zero[group] += int(empty)
    return {name: {"map": float(np.mean(values)) if values else None,
                   "queries": len(values), "zero_positive_queries": zero[name]}
            for name, values in buckets.items()}
