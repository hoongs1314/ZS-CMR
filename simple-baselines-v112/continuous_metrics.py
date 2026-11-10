"""连续CLIP评价：完整排序、精确分数并列，复用已验证的并列期望公式。"""
import numpy as np
from gzsl_metrics import tie_aware_from_counts

def score_row(scores, relevant):
    # 不引入容差：只有数值完全相等才算并列；候选顺序不参与打破并列。
    order=np.argsort(-scores,kind='stable')
    sorted_scores=scores[order]
    starts=np.r_[0,np.flatnonzero(sorted_scores[1:]!=sorted_scores[:-1])+1]
    counts=np.diff(np.r_[starts,len(scores)])
    positives=np.add.reduceat(np.asarray(relevant,dtype=np.float64)[order],starts)
    return tie_aware_from_counts(counts[None],positives[None])[0]

def evaluate_cosine(q,g,query_labels,gallery_labels,seen_columns,unseen_columns,device='cuda:1',batch_size=16):
    import torch
    assert len(g)>0 and np.isfinite(q).all() and np.isfinite(g).all()
    ql=np.asarray(query_labels,dtype=np.float32);gl=np.asarray(gallery_labels,dtype=np.float32)
    qt=torch.as_tensor(q,dtype=torch.float32,device=device);gt=torch.as_tensor(g,dtype=torch.float32,device=device)
    columns={'any':np.arange(ql.shape[1]),'seen':seen_columns,'unseen':unseen_columns}
    arrays={key:[] for key in columns}
    with torch.inference_mode():
        for start in range(0,len(q),batch_size):
            scores=(qt[start:start+batch_size]@gt.T).cpu().numpy()
            for name,cols in columns.items():
                rel=(ql[start:start+len(scores)][:,cols]@gl[:,cols].T)>0
                arrays[name].extend(score_row(a,b) for a,b in zip(scores,rel))
    arrays={k:np.asarray(v).reshape(-1,4) for k,v in arrays.items()}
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

