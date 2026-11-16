"""连续特征评价：完整排序、精确分数并列，复用已验证的并列期望公式。"""
import numpy as np
from .hashing import tie_aware_from_counts

def score_row(scores, relevant):
    # 不引入容差：只有数值完全相等才算并列；候选顺序不参与打破并列。
    order=np.argsort(-scores,kind='stable')
    sorted_scores=scores[order]
    starts=np.r_[0,np.flatnonzero(sorted_scores[1:]!=sorted_scores[:-1])+1]
    counts=np.diff(np.r_[starts,len(scores)])
    positives=np.add.reduceat(np.asarray(relevant,dtype=np.float64)[order],starts)
    return tie_aware_from_counts(counts[None],positives[None])[0]

def score_batch_torch(scores, relations):
    """在设备上逐名次求并列期望，与counts公式等价，避免完整库排序反复传回CPU。"""
    import torch
    ordered,order=torch.sort(scores,dim=1,descending=True,stable=True)
    batch,size=ordered.shape
    rank=torch.arange(size,device=scores.device).expand(batch,-1)
    starts=torch.ones_like(ordered,dtype=torch.bool);starts[:,1:]=ordered[:,1:]!=ordered[:,:-1]
    ends=torch.ones_like(starts);ends[:,:-1]=starts[:,1:]
    first=torch.cummax(torch.where(starts,rank,0),dim=1).values
    last=torch.flip(torch.cummin(torch.flip(torch.where(ends,rank,size-1),[1]),dim=1).values,[1])
    count=(last-first+1).to(torch.float64);position=rank.to(torch.float64)
    result={}
    for name,rel in relations.items():
        hits=torch.gather(rel.to(torch.float64),1,order)
        prefix=torch.cat([torch.zeros((batch,1),device=scores.device,dtype=torch.float64),hits.cumsum(1)],dim=1)
        before=prefix.gather(1,first);positive=prefix.gather(1,last+1)-before
        probability=positive/count
        conditional=torch.where(count>1,(positive-1)/(count-1).clamp_min(1),0.)
        # 并列组第j项为相关时，前j-1项的相关数期望为(j-1)(m-1)/(n-1)。
        contribution=probability*(before+1+(position-first)*conditional)/(position+1)
        total=prefix[:,-1];limit=min(50,size)
        result[name]=torch.stack([contribution.sum(1)/total.clamp_min(1),
            probability[:,:limit].sum(1)/limit,
            contribution[:,:limit].sum(1)/total.clamp(min=1,max=50),total],dim=1).cpu().numpy()
    return result

def evaluate_cosine(q,g,query_labels,gallery_labels,seen_columns,unseen_columns,device='cuda:1',batch_size=16):
    import torch
    assert len(g)>0 and np.isfinite(q).all() and np.isfinite(g).all()
    ql=np.asarray(query_labels,dtype=np.float32);gl=np.asarray(gallery_labels,dtype=np.float32)
    qt=torch.as_tensor(q,dtype=torch.float32,device=device);gt=torch.as_tensor(g,dtype=torch.float32,device=device)
    columns={'any':np.arange(ql.shape[1]),'seen':seen_columns,'unseen':unseen_columns}
    arrays={key:[] for key in columns}
    qlt=torch.as_tensor(ql,device=device);glt=torch.as_tensor(gl,device=device)
    with torch.inference_mode():
        for start in range(0,len(q),batch_size):
            tensor_scores=qt[start:start+batch_size]@gt.T
            tensor_relations={name:qlt[start:start+len(tensor_scores)][:,cols]@glt[:,cols].T>0
                              for name,cols in columns.items()}
            if str(device).startswith('cuda'):
                values=score_batch_torch(tensor_scores,tensor_relations)
                for name in columns:arrays[name].extend(values[name])
            else:
                scores=tensor_scores.cpu().numpy()
                relations={name:value.cpu().numpy() for name,value in tensor_relations.items()}
                # CPU参考路径保留完整排序及counts公式，供独立回归核验。
                for row,score in enumerate(scores):
                    order=np.argsort(-score,kind='stable');ordered=score[order]
                    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
                    counts=np.diff(np.r_[starts,len(score)])
                    for name in columns:
                        positives=np.add.reduceat(relations[name][row,order].astype(np.float64),starts)
                        arrays[name].append(tie_aware_from_counts(counts[None],positives[None])[0])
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
