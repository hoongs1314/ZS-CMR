"""PQ全库ADC评价；浮点距离采用精确并列，不送入整数汉明评分接口。"""
import numpy as np
import torch
from evaluation.metrics.continuous import score_batch_torch


def evaluate_adc(pq, queries, codes, ql, gl, seen_columns, unseen_columns, device='cuda:1', batch_size=16):
    ql = np.asarray(ql, dtype=np.float32)
    qt = torch.as_tensor(ql, device=device)
    gt = torch.as_tensor(np.asarray(gl, dtype=np.float32), device=device)
    columns = {'any':np.arange(ql.shape[1]), 'seen':seen_columns, 'unseen':unseen_columns}
    arrays = {name:[] for name in columns}
    # ADC在CPU float64按码本顺序累加；GPU只负责完整排序和公共并列评分。
    # 这样不会因float32转换而把不同距离人为合并成并列组。
    with torch.inference_mode():
        for start in range(0,len(queries),batch_size):
            scores = torch.as_tensor(-pq.adc(queries[start:start+batch_size], codes), device=device)
            rel = {name:qt[start:start+len(scores)][:,cols] @ gt[:,cols].T > 0 for name,cols in columns.items()}
            values = score_batch_torch(scores, rel)
            for name in arrays:arrays[name].extend(values[name])
    arrays = {k:np.asarray(v) for k,v in arrays.items()}
    seen, unseen = ql[:,seen_columns].any(1), ql[:,unseen_columns].any(1)
    groups = {'seen_semantics':('seen',seen), 'unseen_semantics':('unseen',unseen),
        'pure_unseen':('unseen',unseen & ~seen), 'mixed_unseen_semantics':('unseen',seen & unseen),
        'pure_seen_any_label':('any',seen & ~unseen), 'pure_unseen_any_label':('any',unseen & ~seen),
        'mixed_any_label':('any',seen & unseen), 'overall_any_label':('any',np.ones(len(ql),bool))}
    metrics = {}
    for name,(scope,mask) in groups.items():
        v = arrays[scope][mask]
        metrics[name] = dict(queries=int(mask.sum()),gallery_count=len(codes),zero_positive_queries=int((v[:,3]==0).sum()),
            **{f:float(v[:,i].mean()) if len(v) else None for i,f in enumerate(['map_all','p50','map50'])})
    metrics['harmonic'] = {}
    for f in ['map_all','p50','map50']:
        s,u = metrics['seen_semantics'][f],metrics['unseen_semantics'][f]
        metrics['harmonic'][f] = None if s is None or u is None else 2*s*u/(s+u) if s+u else 0.
    return metrics,arrays
