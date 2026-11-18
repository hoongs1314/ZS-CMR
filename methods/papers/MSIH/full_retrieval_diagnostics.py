"""固定现有模型和划分的完整检索诊断；仅写新评价目录。"""
import os, sys
from pathlib import Path as _RuntimePath
sys.path.insert(0, str(next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())))
from tools.runtime.config import settings, dataset_paths
import argparse, csv, hashlib, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

ROOT = (settings()['root']/'methods/papers/MSIH')
SPLITS = (settings()['processed'])
FEATURES = (settings()['features'])
DATASETS = ("mirflickr", "nuswide", "coco2017")
BITS = (8,16,32,64,128)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

def dump(p,x):
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8")
    t.replace(p)

def ap(hits,total):
    h=np.asarray(hits,dtype=np.float64)
    k=h.shape[1]; found=h.sum(1)
    num=(h.cumsum(1)/np.arange(1,k+1)*h).sum(1)
    return np.stack([num/np.maximum(found,1),
                     num/np.maximum(np.minimum(total,k),1),
                     found/k,found/np.maximum(total,1),
                     found==0,total==0],axis=1)

def groups(ql,s,u):
    a=ql[:,s].any(1);b=ql[:,u].any(1)
    return dict(all=np.ones(len(ql),bool),pure_seen=a&~b,pure_unseen=b&~a,
                mixed=a&b,with_seen=a,with_unseen=b)

def ranking(q,g,qu,gu,device,is_hash,batch=64):
    q=torch.as_tensor(q,dtype=torch.float32,device=device)
    g=torch.as_tensor(g,dtype=torch.float32,device=device)
    if not is_hash:
        q=torch.nn.functional.normalize(q,dim=1)
        g=torch.nn.functional.normalize(g,dim=1)
    n=len(g); order=torch.arange(n,0,-1,device=device,dtype=torch.int64)
    gu=torch.as_tensor(gu,device=device)
    uni=[];dom=[]
    for a in range(0,len(q),batch):
        score=q[a:a+batch]@g.T
        allowed=gu[None,:]==torch.as_tensor(qu[a:a+batch],device=device)[:,None]
        if is_hash:
            key=score.to(torch.int64)*(n+1)+order
            ix=key.topk(50,dim=1,sorted=True).indices
            dx=key.masked_fill(~allowed,torch.iinfo(torch.int64).min).topk(50,dim=1,sorted=True).indices
        else:
            ix=torch.argsort(score,dim=1,descending=True,stable=True)[:,:50]
            dx=torch.argsort(score.masked_fill(~allowed,-torch.inf),dim=1,descending=True,stable=True)[:,:50]
        uni.append(ix.cpu().numpy());dom.append(dx.cpu().numpy())
    return np.concatenate(uni),np.concatenate(dom)

def analyze(q,g,ql,gl,seen,unseen,names,train_counts,device,is_hash,save):
    gr=groups(ql,seen,unseen); gu=gl[:,unseen].any(1);qu=gr["with_unseen"]
    assert min(gu.sum(),(~gu).sum())>=50
    ranks=ranking(q,g,qu,gu,device,is_hash)
    # 全库相关样本数仅依赖标签；分块计算，避免建立巨大的持久矩阵。
    totals={p:{s:[] for s in ("all","seen","unseen")} for p in ("unified","domain")}
    gt=torch.as_tensor(gl,dtype=torch.float32,device=device)
    for start in range(0,len(ql),64):
        qt=torch.as_tensor(ql[start:start+64],dtype=torch.float32,device=device)
        allowed=torch.as_tensor(qu[start:start+64,None]==gu[None,:],device=device)
        for scope,cols in (("all",np.arange(ql.shape[1])),("seen",seen),("unseen",unseen)):
            rel=(qt[:,cols]@gt[:,cols].T)>0
            totals["unified"][scope].append(rel.sum(1).cpu().numpy())
            totals["domain"][scope].append((rel&allowed).sum(1).cpu().numpy())
    records=[];comps=[];classes=[];saved={}
    for gallery,rank in zip(("unified","domain"),ranks):
        selected=gl[rank]>0
        hit_s=(selected[:,:,seen]&ql[:,None,seen].astype(bool)).any(2)
        hit_u=(selected[:,:,unseen]&ql[:,None,unseen].astype(bool)).any(2)
        category=np.stack([(hit_s&~hit_u).mean(1),(hit_u&~hit_s).mean(1),
                           (hit_s&hit_u).mean(1),(~hit_s&~hit_u).mean(1)],axis=1)
        assert np.allclose(category.sum(1),1)
        saved[gallery+"_rank"]=rank.astype(np.int32)
        for group,mask in gr.items():
            if mask.any():
                comps.append(dict(gallery=gallery,query_group=group,queries=int(mask.sum()),
                    **dict(zip(("seen_only","unseen_only","both","neither"),category[mask].mean(0).tolist()))))
        for scope,hits in (("all",hit_s|hit_u),("seen",hit_s),("unseen",hit_u)):
            total=np.concatenate(totals[gallery][scope])
            values=ap(hits,total)
            saved[gallery+"_"+scope]=values
            valid=np.ones(len(ql),bool) if scope=="all" else gr["with_"+scope]
            for group,mask in gr.items():
                mask=mask&valid
                if not mask.any(): continue
                m=values[mask].mean(0)
                records.append(dict(gallery=gallery,query_group=group,relevance=scope,
                    queries=int(mask.sum()),map=float(m[0]),ap_capped=float(m[1]),
                    p50=float(m[2]),r50=float(m[3]),no_hits=int(values[mask,4].sum()),
                    zero_positive=int(values[mask,5].sum())))
        if gallery=="unified":
            for c,name in enumerate(names):
                mask=ql[:,c]>0; count=int(mask.sum())
                gc=int(gl[:,c].sum())
                v=ap(selected[mask,:,c],np.full(count,gc)) if count else None
                m=v.mean(0) if count else [None]*6
                classes.append(dict(column=c,class_name=name,domain="seen" if c in seen else "unseen",
                    queries=count,gallery_positive=gc,training_positive=int(train_counts[c]),
                    map=m[0],ap_capped=m[1],p50=m[2],r50=m[3],
                    no_hits=int(v[:,4].sum()) if count else None))
    np.savez_compressed(save,**saved)
    return dict(metrics=records,composition=comps,classes=classes)

def regression(result,reference):
    for direction,rd in result["directions"].items():
        rows=rd["metrics"]
        for name,value in reference["directions"][direction]["author_unified"].items():
            group,scope = ("with_seen","seen") if name=="seen_semantics" else (("with_unseen","unseen") if name=="unseen_semantics" else (("all" if name=="overall" else name),"all"))
            x=next(x for x in rows if (x["gallery"],x["query_group"],x["relevance"])==("unified",group,scope))
            assert x["queries"]==value["queries"]
            assert abs(x["map"]-value["map"])<1e-10,(direction,name,x["map"],value["map"])
        for name,group in (("closed","pure_seen"),("open","with_unseen")):
            x=next(x for x in rows if (x["gallery"],x["query_group"],x["relevance"])==("domain",group,"all"))
            assert abs(x["map"]-reference["directions"][direction]["author_domain_approx"][name]["map"])<1e-10

def global_cache(ds,labels,eligible,out):
    root=FEATURES/(ds+"_clip_heads");path=out/(ds+"_clip_globals.npz")
    fingerprint=dict(metadata=sha(root/"metadata.json"),labels=sha(SPLITS/(ds+"_splits")/"labels_task.npy"),
                     eligible=hashlib.sha256(eligible.tobytes()).hexdigest())
    if path.exists():
        assert json.loads(path.with_suffix(".json").read_text())["fingerprint"]==fingerprint
        z=np.load(path);return z["image"],z["text"]
    image=np.empty((len(eligible),512),np.float32);text=np.empty_like(image)
    def read(row):
        item=np.load(root/"features"/f"{int(row):08d}.npy",allow_pickle=True).item()
        assert item["row_index"]==row
        assert np.array_equal(np.asarray(item["label"]).reshape(-1),labels[row])
        a=np.asarray(item["image_feat"],dtype=np.float32).reshape(512)
        b=np.asarray(item["text_feat"],dtype=np.float32).reshape(512)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.linalg.norm(a)>0 and np.linalg.norm(b)>0
        return a,b
    start=time.time()
    # 按小块提交，避免线程任务队列保留全部注意力特征。
    with ThreadPoolExecutor(max_workers=4) as pool:
        for base in range(0,len(eligible),1000):
            for j,(a,b) in enumerate(pool.map(read,eligible[base:base+1000])):
                image[base+j]=a;text[base+j]=b
            if base%10000==0: print(f"CLIP cache {ds}: {min(base+1000,len(eligible))}/{len(eligible)} {time.time()-start:.1f}s",flush=True)
    np.savez(path,image=image,text=text,rows=eligible)
    dump(path.with_suffix(".json"),dict(fingerprint=fingerprint,count=len(eligible),sha256=sha(path)))
    return image,text

def self_test(device):
    # 全并列哈希码必须按原始行号升序；域筛选仍保留相同并列规则。
    q=np.ones((3,8),np.float32);g=np.ones((120,8),np.float32)
    qu=np.array([0,1,1],bool);gu=np.arange(120)%2==1
    r,d=ranking(q,g,qu,gu,device,True)
    assert np.array_equal(r,np.tile(np.arange(50),(3,1)))
    assert np.array_equal(d[0],np.arange(0,100,2))
    assert np.array_equal(d[1],np.arange(1,100,2))
    v=ap(np.array([[1,0,1],[0,0,0]]),np.array([5,4]))
    assert abs(v[0,0]-5/6)<1e-12 and abs(v[0,1]-5/9)<1e-12 and v[1,0]==0
    # GPU cosine 排名对照独立 CPU float64 排名。
    rng=np.random.default_rng(42);q=rng.normal(size=(3,16));g=rng.normal(size=(120,16))
    r,d=ranking(q,g,qu,gu,device,False)
    score=(q/np.linalg.norm(q,axis=1,keepdims=True))@(g/np.linalg.norm(g,axis=1,keepdims=True)).T
    assert np.array_equal(r,np.argsort(-score,axis=1,kind="stable")[:,:50])
    print("SELF_TEST PASS",flush=True)

def main():
    pa=argparse.ArgumentParser();pa.add_argument("--device",default="cuda:0")
    pa.add_argument("--output",type=Path,default=ROOT/"runs/full_retrieval_20261106")
    pa.add_argument("--self-test",action="store_true");args=pa.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=args.device;assert device in ("cuda:0","cuda:1")
    assert "4090" in torch.cuda.get_device_name(torch.device(device))
    self_test(device)
    if args.self_test:return
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    source_hash=sha(__file__);jobs=[]
    for ds in DATASETS:
        sd=SPLITS/(ds+"_splits");labels=np.load(sd/"labels_task.npy")
        names=[c["name"] for c in json.loads((sd/"classes.json").read_text())["columns"]]
        folds={f:dict(np.load(sd/f"fold_{f}.npz")) for f in (1,2,3)}
        eligible=np.sort(folds[1]["eligible"]);ci,ct=global_cache(ds,labels,eligible,out)
        for fold,sp in folds.items():
            qr=np.sort(sp["query"]);gr=np.sort(sp["gallery"]);seen=sp["seen_columns"];unseen=sp["unseen_columns"]
            assert not np.intersect1d(qr,gr).size
            assert not labels[sp["train"]][:,unseen].any()
            assert np.array_equal(eligible,np.sort(sp["eligible"]))
            fingerprint=dict(labels=sha(sd/"labels_task.npy"),fold=sha(sd/f"fold_{fold}.npz"),
                feature_metadata=sha(FEATURES/(ds+"_clip_heads")/"metadata.json"))
            for bits in (*BITS,0):
                model="CLIP" if bits==0 else "MSIH";name=f"{ds}_fold{fold}_{model}_{bits}"
                target=out/(name+".json")
                if target.exists():
                    result=json.loads(target.read_text());assert result["source_sha256"]==source_hash
                    assert result["fingerprint"]==fingerprint
                else:
                    if bits:
                        old=ROOT/"runs/full_experiment"/f"{ds}_fold{fold}_{bits}bit"
                        mm=json.loads((old/"metrics.json").read_text())
                        assert mm["fingerprint"]["labels"]==fingerprint["labels"]
                        assert mm["fingerprint"]["fold"]==fingerprint["fold"]
                        assert mm["fingerprint"]["metadata"]==fingerprint["feature_metadata"]
                        z=dict(np.load(old/"hash_codes.npz"))
                        assert np.array_equal(qr,z["query_rows"]) and np.array_equal(gr,z["gallery_rows"])
                        vectors={k:z[k] for k in ("query_image","query_text","gallery_image","gallery_text")}
                        for a in vectors.values():assert np.isin(a,[-1,1]).all()
                    else:
                        qi=np.searchsorted(eligible,qr);gi=np.searchsorted(eligible,gr)
                        assert np.array_equal(eligible[qi],qr) and np.array_equal(eligible[gi],gr)
                        vectors=dict(query_image=ci[qi],query_text=ct[qi],gallery_image=ci[gi],gallery_text=ct[gi])
                    result=dict(dataset=ds,fold=fold,model=model,bits=bits,source_sha256=source_hash,
                        fingerprint=fingerprint,device=device,directions={})
                    if bits:result["hash_codes_sha256"]=sha(old/"hash_codes.npz")
                    for direction,qm,gm in (("I2T","image","text"),("T2I","text","image")):
                        result["directions"][direction]=analyze(vectors["query_"+qm],vectors["gallery_"+gm],
                            labels[qr],labels[gr],seen,unseen,names,labels[sp["train"]].sum(0),
                            device,bool(bits),out/(name+"_"+direction+"_ranks.npz"))
                    if bits:
                        regression(result,json.loads((ROOT/"runs/author_metric_reeval"/f"{ds}_fold{fold}_{bits}bit.json").read_text()))
                    dump(target,result)
                jobs.append(name)
                print(f"{len(jobs)}/54 COMPLETE {name}",flush=True)
        del ci,ct
    output={key:[] for key in ("metrics","composition","classes")}
    for name in jobs:
        job=json.loads((out/(name+".json")).read_text())
        for di,sections in job["directions"].items():
            ident={k:job[k] for k in ("dataset","fold","model","bits")};ident["direction"]=di
            for key,rows in sections.items():
                output[key].extend([{**ident,**r} for r in rows])
    for key,rows in output.items():
        with (out/(key+".csv")).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(out/"protocol.json",dict(status="complete",jobs=len(jobs),hash_jobs=45,clip_jobs=9,
        source_sha256=source_hash,device=device,gpu=torch.cuda.get_device_name(torch.device(device)),
        torch=torch.__version__,training="unchanged",topk=50,
        primary_ap="precision at each hit summed / number of top50 hits; zero hits=0",
        ap_capped="precision at each hit summed / min(50,total relevant gallery samples)",
        recall="top50 relevant hits / all relevant gallery samples",
        query_groups="pure_seen, pure_unseen, mixed, with_seen, with_unseen, all",
        domain="query and gallery both pure-seen or both any-unseen",
        class_ap="query contains class c; gallery relevance requires class c",
        ties="ascending global row; hash exact integer keys, CLIP stable descending float32 cosine",
        clip="frozen stored CLIP ViT-B/16 global features, L2 normalized, no training or re-extraction",
        regression="all 45 hash jobs reproduce previous unified and domain AP within 1e-10",
        output_rows={k:len(v) for k,v in output.items()}))
    print("ALL COMPLETE",flush=True)

if __name__=="__main__":main()

