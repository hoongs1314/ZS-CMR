"""固定三折训练与编码入口。正式评价由 evaluate_codes.py 调用既有共同评分程序。"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from tzshml import Parameters,TZSHML
from preprocessing import KernelMap,make_missing

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def validate_split(split,labels):
    train,query,gallery=[split[k] for k in ("train","query","gallery")]
    seen,unseen=split["seen_columns"],split["unseen_columns"]
    if len(train)!=5000 or len(query)!=4000:
        raise ValueError("当前入口只接受固定 5000/4000 三折协议")
    if len(np.unique(train))!=len(train) or len(np.unique(query))!=len(query) or len(np.unique(gallery))!=len(gallery):
        raise ValueError("索引含重复样本")
    if np.intersect1d(train,query).size or np.intersect1d(query,gallery).size:
        raise ValueError("训练/查询/候选隔离失败")
    if not np.isin(train,gallery).all() or not np.array_equal(np.sort(np.r_[query,gallery]),np.sort(split["eligible"])):
        raise ValueError("候选库须为全部样本去掉查询，且包含训练样本")
    if labels[train][:,unseen].any() or not labels[train][:,seen].any(0).all():
        raise ValueError("训练包含未见标签，或未覆盖全部已见类别")
    if not np.isin(labels,[0,1]).all() or not labels[split["eligible"]].any(1).all():
        raise ValueError("完整任务标签必须是非空多标签 0/1")
    if not np.array_equal(np.sort(np.r_[seen,unseen]),np.arange(labels.shape[1])):
        raise ValueError("已见/未见类别列不构成完整划分")
    return train,query,gallery,seen,unseen

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--splits",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True,help="含 image.npy,text.npy,row_index.npy,manifest.json")
    parser.add_argument("--attributes",type=Path,required=True,help="NPZ: embeddings[C,D], class_names[C]")
    parser.add_argument("--guide",type=Path,default=Path(__file__).resolve().parents[1]/"零样本跨模态检索固定实验指导方案.md")
    parser.add_argument("--fold",type=int,choices=[1,2,3],required=True)
    parser.add_argument("--active-bits",type=int,default=2)
    parser.add_argument("--sparsity",type=float,default=.05)
    parser.add_argument("--missing-rate",type=float,default=0.)
    parser.add_argument("--seed",type=int,default=2024)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=1024)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError("输出目录已经存在，避免覆盖历史结果")
    if "版本：1.1.2" not in args.guide.read_text(encoding="utf-8"):
        raise ValueError("当前入口绑定指南 1.1.2；指南变更后先核对再更新入口")
    labels=np.load(args.splits/"labels_task.npy",allow_pickle=False)
    split_path=args.splits/f"fold_{args.fold}.npz"
    with np.load(split_path,allow_pickle=False) as f: split={k:f[k] for k in f.files}
    train,query,gallery,seen,unseen=validate_split(split,labels)
    image=np.load(args.features/"image.npy",mmap_mode="r",allow_pickle=False)
    text=np.load(args.features/"text.npy",mmap_mode="r",allow_pickle=False)
    rows=np.load(args.features/"row_index.npy",allow_pickle=False)
    if not np.array_equal(rows,np.sort(split["eligible"])) or len(image)!=len(rows) or len(text)!=len(rows):
        raise ValueError("全局特征的 row_index 与固定 eligible 样本集不一致")
    classes=json.loads((args.splits/"classes.json").read_text(encoding="utf-8"))
    # 类别名称字段按实际固定 classes.json 核对；禁止静默按字母序重排。
    names=[item["name"] for item in classes["columns"]]
    with np.load(args.attributes,allow_pickle=False) as f:
        attributes=f["embeddings"]; attribute_names=f["class_names"].astype(str).tolist()
    if names!=attribute_names or attributes.shape[0]!=labels.shape[1]:
        raise ValueError("类别向量 class_names 必须严格匹配 classes.json")
    provenance=json.loads((args.features/"manifest.json").read_text(encoding="utf-8"))
    if provenance.get("complete") is not True:
        raise ValueError("全局特征缓存未标为 complete")
    for filename,expected in provenance["file_sha256"].items():
        if sha(args.features/filename)!=expected:raise ValueError("特征文件签名不符: "+filename)
    row_to_offset=np.full(len(labels),-1,dtype=np.int64)
    row_to_offset[rows]=np.arange(len(rows))
    p=Parameters(active_bits=args.active_bits,sparsity=args.sparsity,seed=args.seed)
    p.code_dimension
    print("Fitting train-only kernels", flush=True)
    kernels=[KernelMap.fit(x[row_to_offset[train]], seed=args.seed) for x in (image,text)]
    x1,x2=[k.transform(x[row_to_offset[train]]) for k,x in zip(kernels,(image,text))]
    yl=labels[train][:,seen]
    complete,missing,masked=make_missing(yl,args.missing_rate,args.seed)
    print("Training TZSHML", asdict(p), flush=True)
    model=TZSHML(p).fit(x1[complete],x2[complete],yl[complete],attributes[seen],
                       x1[missing],x2[missing],masked)
    print("Training complete", model.history_, flush=True)
    args.output.mkdir(parents=True)
    model.save(args.output/"model.npz")
    np.savez_compressed(args.output/"preprocessing.npz",**kernels[0].state("image"),**kernels[1].state("text"))
    np.savez_compressed(args.output/"training_mask.npz",training_rows=train,
                        complete_rows=train[complete],missing_rows=train[missing],observed_labels=masked)
    codes={"query_rows":query,"gallery_rows":gallery}
    for scope,indices in (("query",query),("gallery",gallery)):
        print("Encoding", scope, len(indices), flush=True)
        for modality,kernel,x in zip(("image","text"),kernels,(image,text)):
            parts=[model.encode(kernel.transform(x[row_to_offset[indices[s:s+args.batch_size]]]),modality)
                   for s in range(0,len(indices),args.batch_size)]
            codes[scope+"_"+modality]=np.concatenate(parts)
    np.savez_compressed(args.output/"codes.npz",**codes)
    diagnostics={name:{"unique_codes":len(np.unique(value,axis=0)),
                      "constant_coordinates":int(np.count_nonzero(value.min(0)==value.max(0))),
                      "ones_min":int(value.sum(1).min()),"ones_max":int(value.sum(1).max())}
                 for name,value in codes.items() if name not in ("query_rows","gallery_rows")}
    files=[args.guide,split_path,args.splits/"labels_task.npy",args.splits/"classes.json",args.attributes,
           args.features/"manifest.json",args.features/"row_index.npy",
           Path(__file__),Path(__file__).with_name("tzshml.py"),Path(__file__).with_name("preprocessing.py")]
    record=dict(method="TZSHML-Python-author-code",protocol="1.1.2",parameters=asdict(p),
                dataset=args.splits.name,fold=args.fold,code_dimension=p.code_dimension,
                active_bits=p.active_bits,missing_rate=args.missing_rate,
                splits=str(args.splits.resolve()),features=str(args.features.resolve()),
                feature_manifest=provenance,training_samples=len(train),
                configuration_source="作者 MIRFlickr demo 配置迁移；未使用检查标签调参",
                diagnostics=diagnostics,input_sha256={str(f):sha(f) for f in files},
                evaluation_status="尚未运行共同评价")
    (args.output/"run.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(diagnostics,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
