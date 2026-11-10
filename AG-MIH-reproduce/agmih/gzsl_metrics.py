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


# 固定实验方案 v1.1：以下接口保留旧评分接口，新增显式版本，避免改写历史结果。
def tie_aware_from_counts(counts, positives, topk=50):
    """按分数从高到低的并列组解析求期望，不依赖候选文件顺序。"""
    import numpy as np
    n = np.asarray(counts, dtype=np.float64)
    m = np.asarray(positives, dtype=np.float64)
    a = np.cumsum(n, axis=1) - n
    b = np.cumsum(m, axis=1) - m
    size = int(n.sum(1).max()) if len(n) else 0
    harmonic = np.r_[0., np.cumsum(1. / np.arange(1, size + 1))]
    # 组内第 j 位为相关项时，前 j-1 位相关数的条件期望为 (j-1)(m-1)/(n-1)。
    c = np.divide(m-1, n-1, out=np.zeros_like(m), where=n>1)
    probability = np.divide(m, n, out=np.zeros_like(m), where=n>0)
    def contribution(t):
        h = harmonic[(a+t).astype(np.int64)] - harmonic[a.astype(np.int64)]
        return (probability * ((b+1-c*(a+1))*h+c*t)).sum(1)
    total = m.sum(1)
    limited = np.minimum(n, np.maximum(0, topk-a))
    ap = contribution(n) / np.maximum(1, total)
    ap50 = contribution(limited) / np.maximum(1, np.minimum(topk,total))
    p50 = (probability*limited).sum(1) / max(1,min(topk,size))
    return np.stack([ap,p50,ap50,total],axis=1)


def evaluate_direction_v11(query_codes, gallery_codes, query_labels, gallery_labels,
                           seen_columns, unseen_columns, device='cuda:1', batch_size=32):
    """项目正式重评接口：完整库、语义标签、精确整数分数并列期望。"""
    import numpy as np
    import torch
    q=np.asarray(query_codes);g=np.asarray(gallery_codes)
    assert q.ndim==g.ndim==2 and q.shape[1]==g.shape[1]
    assert np.isfinite(q).all() and np.isfinite(g).all()
    # 支持普通 +/-1 码及 AG-MIH 区域码和；保持原方法的内积排名，不再次 sign。
    assert np.equal(q,np.round(q)).all() and np.equal(g,np.round(g)).all()
    bound=int(np.sum(np.max(np.abs(q),axis=0).astype(np.int64)*np.max(np.abs(g),axis=0).astype(np.int64)))
    assert bound<2**23, '整数内积须能由 float32 精确表示'
    qt=torch.as_tensor(q,dtype=torch.float32,device=device)
    gt=torch.as_tensor(g,dtype=torch.float32,device=device)
    ql=np.asarray(query_labels,dtype=np.float32);gl=np.asarray(gallery_labels,dtype=np.float32)
    qlt=torch.as_tensor(ql,device=device);glt=torch.as_tensor(gl,device=device)
    columns={'any':np.arange(ql.shape[1]),'seen':seen_columns,'unseen':unseen_columns}
    arrays={key:[] for key in columns}
    with torch.inference_mode():
        for start in range(0,len(q),batch_size):
            end=min(start+batch_size,len(q));score=qt[start:end]@gt.T
            index=(bound-score.to(torch.int64))
            counts=torch.zeros((end-start,2*bound+1),dtype=torch.float64,device=device)
            counts.scatter_add_(1,index,torch.ones_like(score,dtype=torch.float64))
            n=counts.cpu().numpy()
            for name,cols in columns.items():
                rel=(qlt[start:end][:,cols]@glt[:,cols].T)>0
                positive=torch.zeros_like(counts)
                positive.scatter_add_(1,index,rel.to(torch.float64))
                arrays[name].append(tie_aware_from_counts(n,positive.cpu().numpy()))
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    seen=ql[:,seen_columns].any(1);unseen=ql[:,unseen_columns].any(1)
    groups={'seen_semantics':('seen',seen),'unseen_semantics':('unseen',unseen),
            'pure_unseen':('unseen',unseen&~seen),'mixed_unseen_semantics':('unseen',seen&unseen),
            'pure_seen_any_label':('any',seen&~unseen),'pure_unseen_any_label':('any',unseen&~seen),
            'mixed_any_label':('any',seen&unseen),'overall_any_label':('any',np.ones(len(q),bool))}
    metrics={}
    for name,(scope,mask) in groups.items():
        v=arrays[scope][mask]
        metrics[name]={'queries':int(mask.sum()),'gallery_count':len(g),
            'zero_positive_queries':int((v[:,3]==0).sum()),
            **{field:float(v[:,i].mean()) if len(v) else None for i,field in enumerate(['map_all','p50','map50'])}}
    # H 在每折、每方向内部计算，汇总时再求均值，不能用均值的 H 替换。
    metrics['harmonic']={}
    for field in ['map_all','p50','map50']:
        s=metrics['seen_semantics'][field];u=metrics['unseen_semantics'][field]
        metrics['harmonic'][field]=None if s is None or u is None else (2*s*u/(s+u) if s+u else 0.)
    return metrics,arrays
