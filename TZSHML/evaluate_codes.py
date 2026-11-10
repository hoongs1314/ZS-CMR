"""调用已冻结的共同评分接口；0/1 -> +/-1 保证排序恰为汉明距离。"""
import argparse,json
from pathlib import Path
import numpy as np
from run_fixed_fold import sha
from gzsl_metrics import evaluate_direction_v11

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda:1"],default="cuda:1")
    a=p.parse_args()
    out=a.run/"evaluation_v112"
    if out.exists():raise FileExistsError("评价输出已存在")
    cfg=json.loads((a.run/"run.json").read_text(encoding="utf-8"))
    labels=np.load(Path(cfg["splits"])/"labels_task.npy",allow_pickle=False)
    with np.load(Path(cfg["splits"])/f"fold_{cfg['fold']}.npz",allow_pickle=False) as f:
        seen,unseen=f["seen_columns"],f["unseen_columns"]
        query,gallery=f["query"],f["gallery"]
    with np.load(a.run/"codes.npz",allow_pickle=False) as f: codes={k:f[k] for k in f.files}
    if not np.array_equal(query,codes["query_rows"]) or not np.array_equal(gallery,codes["gallery_rows"]):
        raise ValueError("编码样本名单与固定折不一致")
    out.mkdir()
    result={};arrays={"query_rows":query,"gallery_rows":gallery}
    for direction,qm,gm in (("I2T","image","text"),("T2I","text","image")):
        q,g=codes["query_"+qm],codes["gallery_"+gm]
        if not np.isin(q,[0,1]).all() or not np.isin(g,[0,1]).all():
            raise ValueError("编码不是二值 0/1")
        # 整数转换：内积 D-2*Hamming，无需假定各码具有相同的有效位数。
        q=(2*q.astype(np.int16)-1).astype(np.int8)
        g=(2*g.astype(np.int16)-1).astype(np.int8)
        result[direction],values=evaluate_direction_v11(q,g,labels[query],labels[gallery],seen,unseen,a.device,16)
        for scope,v in values.items():arrays[direction+"_"+scope]=v
    np.savez_compressed(out/"per_query.npz",**arrays)
    record=dict(protocol="1.1.2",method=cfg["method"],dataset=cfg["dataset"],fold=cfg["fold"],
                seed=cfg["parameters"]["seed"],actual_bits=cfg["code_dimension"],
                active_bits=cfg["active_bits"],directions=result,
                code_sha256=sha(a.run/"codes.npz"),evaluator_sha256=sha(Path(__file__).with_name("gzsl_metrics.py")))
    (out/"results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()
