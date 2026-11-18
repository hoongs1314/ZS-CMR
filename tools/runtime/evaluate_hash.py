"""将本项目 TZSHML/ZSDH 编码交给既有公共评分器，不改变评分定义。"""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluation.evaluate_features import fixed_split, sha, positions
from evaluation.metrics.hashing import evaluate_direction_v11

def load_codes(source, split, method):
    if method=="ZSDH_ACC":
        from scipy.io import loadmat
        data=loadmat(source)
    else:
        with np.load(source,allow_pickle=False) as z:data=dict(z)
    result={}
    for subset in ("query","gallery"):
        rows=np.asarray(data[subset+"_rows"]).ravel()
        wanted=split[subset]
        if len(rows)!=len(wanted) or len(np.unique(rows))!=len(rows):
            raise ValueError("编码行数/唯一性与固定划分不符")
        index=positions(rows,wanted)
        for mod in ("image","text"):
            key=subset+"_"+mod
            value=np.asarray(data[key+("_codes" if method=="ZSDH_ACC" else "")])
            domain=(-1,1) if method=="ZSDH_ACC" else (0,1)
            if value.ndim!=2 or value.shape[0]!=len(rows) or not np.isin(value,domain).all():
                raise ValueError("非法二值码: "+key)
            # TZSHML 的 0/1 转为 +/-1，使内积排名等价于汉明距离。
            result[key]=value[index] if method=="ZSDH_ACC" else 2*value[index].astype(np.int16)-1
    if len({x.shape[1] for x in result.values()})!=1:raise ValueError("图文码长不一致")
    return result

def main():
    p=argparse.ArgumentParser()
    for k in ("source","splits","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--dataset",required=True);p.add_argument("--fold",type=int,required=True)
    p.add_argument("--method",choices=("TZSHML","ZSDH_ACC"),required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--device",default="cpu")
    a=p.parse_args();labels,split=fixed_split(a.splits,a.dataset,a.fold)
    codes=load_codes(a.source,split,a.method)
    files=[a.source,a.splits/f"fold_{a.fold}.npz",a.splits/"labels_task.npy",Path(__file__)]
    hashes={str(x):sha(x) for x in files}
    a.output.mkdir(parents=True,exist_ok=False)
    record=dict(method=a.method,dataset=a.dataset,fold=a.fold,seed=a.seed,protocol="1.1.3",
                input_sha256=hashes,complete=False,directions={})
    for direction,qm,gm in (("I2T","image","text"),("T2I","text","image")):
        metrics,arrays=evaluate_direction_v11(codes["query_"+qm],codes["gallery_"+gm],
            labels[split["query"]],labels[split["gallery"]],split["seen_columns"],split["unseen_columns"],a.device)
        record["directions"][direction]=metrics
        np.savez_compressed(a.output/(direction+"_per_query.npz"),query_rows=split["query"],
                            gallery_rows=split["gallery"],**arrays)
    if any(sha(x)!=h for x,h in hashes.items()):raise ValueError("评价期间输入变化")
    record["complete"]=True
    (a.output/"results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()
