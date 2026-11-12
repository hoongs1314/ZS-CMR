"""将现有逐样本 CLIP 缓存整理成全局特征矩阵，保留原始 row_index。"""
import argparse,json
from pathlib import Path
import numpy as np
from run_fixed_fold import sha

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--splits",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("目标缓存已经存在")
    report=json.loads((a.source/"report.json").read_text(encoding="utf-8"))
    if report.get("complete") is not True and report.get("status") != "complete":raise ValueError("源特征报告未完成")
    labels=np.load(a.splits/"labels_task.npy",allow_pickle=False)
    with np.load(a.splits/"fold_1.npz",allow_pickle=False) as f:rows=np.sort(f["eligible"])
    entries={}
    for line in (a.source/"manifest.jsonl").read_text(encoding="utf-8").splitlines():
        item=json.loads(line);row=int(item["row_index"])
        if row in entries:raise ValueError("源 manifest 含重复 row_index")
        entries[row]=item
    if set(entries)!=set(rows.tolist()):raise ValueError("源 manifest 样本集与固定 eligible 不一致")
    a.output.mkdir(parents=True)
    arrays=[np.lib.format.open_memmap(a.output/name,mode="w+",dtype=np.float32,shape=(len(rows),512))
            for name in ("image.npy","text.npy")]
    for offset,row in enumerate(rows):
        item=entries[int(row)]
        # 此处读取项目自建、已知来源的 numpy 字典缓存。
        data=np.load(a.source/item["feature_path"],allow_pickle=True).item()
        if int(data["row_index"])!=row or str(data["sample_id"])!=str(item["sample_id"]):
            raise ValueError(f"样本标识不符: {row}")
        if not np.array_equal(np.asarray(data["label"]).reshape(-1),labels[row]):
            raise ValueError(f"标签不符: {row}")
        for array,key in zip(arrays,("image_feat","text_feat")):
            value=np.asarray(data[key]).reshape(-1)
            if value.shape!=(512,) or not np.isfinite(value).all():raise ValueError(f"特征无效: {row}/{key}")
            array[offset]=value
    for array in arrays:array.flush()
    np.save(a.output/"row_index.npy",rows)
    record=dict(complete=True,rows=len(rows),dimension=512,normalization="保持原始缓存，未另做 L2 归一化",
                source=str(a.source.resolve()),source_report=report,
                source_manifest_sha256=sha(a.source/"manifest.jsonl"),
                labels_sha256=sha(a.splits/"labels_task.npy"),
                file_sha256={name:sha(a.output/name) for name in ("image.npy","text.npy","row_index.npy")})
    (a.output/"manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(rows=len(rows),complete=True)))
if __name__=="__main__":main()
