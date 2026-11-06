"""多标签统一库/分域评价；与固定样本划分分开定义。"""
import numpy as np


def average_precision(relevant, ranked, topk):
    total = int(np.count_nonzero(relevant))
    limit = len(ranked) if topk == 0 else min(topk, len(ranked))
    hits = np.asarray(relevant, dtype=bool)[ranked[:limit]]
    if total == 0:
        return 0.0, True
    denominator = total if topk == 0 else min(total, topk)
    return float(((np.cumsum(hits) / np.arange(1, len(hits)+1)) * hits).sum() / denominator), False


def evaluate_direction(query_codes, gallery_codes, query_labels, gallery_labels,
                       seen_columns, unseen_columns, topk=50, mode="unified", score_function=None):
    if topk < 0 or mode not in ("unified", "domain"):
        raise ValueError("评价模式或 Top-K 无效")
    ql, gl = np.asarray(query_labels, dtype=np.float32), np.asarray(gallery_labels, dtype=np.float32)
    qs, qu = ql[:, seen_columns].any(1), ql[:, unseen_columns].any(1)
    gu = gl[:, unseen_columns].any(1)
    names = ("overall", "seen_semantics", "unseen_semantics", "pure_seen", "pure_unseen", "mixed") if mode == "unified" else ("overall", "pure_seen_domain", "any_unseen_domain")
    values, zero = {k: [] for k in names}, dict.fromkeys(names, 0)
    top_ranks = []
    for start in range(0, len(ql), 32):
        end = min(start + 32, len(ql))
        scores = (np.asarray(query_codes[start:end], np.float32) @ np.asarray(gallery_codes, np.float32).T
                  if score_function is None else score_function(start, end))
        if scores.shape != (end-start, len(gl)) or not np.isfinite(scores).all():
            raise ValueError("检索分数尺寸错误或含 NaN/Inf")
        relevant = {"overall": ql[start:end] @ gl.T > 0}
        if mode == "unified":
            relevant.update(seen_semantics=ql[start:end][:, seen_columns] @ gl[:, seen_columns].T > 0,
                            unseen_semantics=ql[start:end][:, unseen_columns] @ gl[:, unseen_columns].T > 0)
        for offset, row in enumerate(range(start, end)):
            candidates = np.arange(len(gl)) if mode == "unified" else np.flatnonzero(gu == qu[row])
            ranked = candidates[np.argsort(-scores[offset, candidates], kind="stable")]
            saved = np.full(50, -1, dtype=np.int64)
            saved[:min(50, len(ranked))] = ranked[:50]
            top_ranks.append(saved)
            if mode == "domain":
                # 分母仅在该查询的允许检索域中计数。
                rel = relevant["overall"][offset].copy()
                rel[gu != qu[row]] = False
                ap, empty = average_precision(rel, ranked, topk)
                selected = ("overall", "any_unseen_domain" if qu[row] else "pure_seen_domain")
                for key in selected:
                    values[key].append(ap)
                    zero[key] += int(empty)
                continue
            for key in ("overall", "seen_semantics", "unseen_semantics"):
                if (key == "seen_semantics" and not qs[row]) or (key == "unseen_semantics" and not qu[row]):
                    continue
                ap, empty = average_precision(relevant[key][offset], ranked, topk)
                values[key].append(ap)
                zero[key] += int(empty)
                if key == "overall":
                    group = "mixed" if qs[row] and qu[row] else ("pure_unseen" if qu[row] else "pure_seen")
                    values[group].append(ap)
                    zero[group] += int(empty)
    result = {key: {"map": float(np.mean(aps)) if aps else None, "queries": len(aps),
                    "zero_positive_queries": zero[key]} for key, aps in values.items()}
    if mode == "unified":
        s, u = result["seen_semantics"]["map"], result["unseen_semantics"]["map"]
        result["harmonic_mean"] = None if s is None or u is None else (2*s*u/(s+u) if s+u else 0.0)
    return result, np.asarray(top_ranks)
