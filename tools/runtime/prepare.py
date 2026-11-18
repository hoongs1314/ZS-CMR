"""公共准备流水线；默认只打印计划，--execute 才写资源或启动特征提取。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from .config import DATASETS, dataset_paths, path, settings

def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def resource_entries(manifest):
    c=settings(); entries=json.loads(Path(manifest).read_text(encoding="utf-8"))["files"]
    if not entries: raise ValueError("资源清单为空；先填写可获取的来源与 SHA-256，或复用已有资源")
    for e in entries:
        target=(c["data"]/e["target"]).resolve()
        if not target.is_relative_to(c["data"]) or target==c["data"]:
            raise ValueError("资源目标必须位于 ZS_CMR_DATA_ROOT 内")
        if len(e["sha256"])!=64 or any(x not in "0123456789abcdef" for x in e["sha256"]):
            raise ValueError("必须提供完整小写 SHA-256")
        if not e.get("source") and not e.get("url"): raise ValueError("资源缺少 source 或 url")
    return entries

def fetch(manifest):
    c=settings()
    for e in resource_entries(manifest):
        dest=(c["data"]/e["target"]).resolve()
        if dest.exists():
            if digest(dest)!=e["sha256"]: raise ValueError("已有文件签名不匹配，保留现场: "+str(dest))
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        part=dest.with_name(dest.name+".partial")
        if part.exists(): raise FileExistsError(part)
        if e.get("source"):
            shutil.copyfile(Path(os.path.expandvars(e["source"])).expanduser(),part)
        else:
            if not e["url"].startswith("https://"): raise ValueError("下载要求 HTTPS")
            with urllib.request.urlopen(e["url"],timeout=60) as response,part.open("xb") as f:
                shutil.copyfileobj(response,f)
        if digest(part)!=e["sha256"]: raise ValueError("下载签名不符；保留 partial: "+str(part))
        part.rename(dest)

def install_splits(dataset):
    c=settings(); d=dataset_paths(dataset)
    from tools.data_access.fixed_splits import validate_directory
    target=d["splits"]
    source=c["split_source"]/dataset
    if target.exists():
        validate_directory(dataset,target)
    elif source.is_dir():
        validate_directory(dataset,source)
        shutil.copytree(source,target)
    else:
        subprocess.run([sys.executable,"-B","-m","tools.data_access.make_fixed_splits",
            "--input",str(d["base"]),"--output",str(target),
            "--train-size","5000","--queries-per-pool","2000","--seed","2024"],
            cwd=c["root"],check=True)


def commands(stage,dataset,models):
    c=settings();d=dataset_paths(dataset);py=[sys.executable,"-B","-u"]
    if stage=="base":
        return [py+["-m","tools.data_access.prepare_datasets",
                    "coco" if dataset=="coco2017" else dataset,"--input",str(d["raw"]),"--output",str(d["base"])]]
    if stage=="features":
        return [py+[str(c["root"]/"methods/papers/MSIH/feature_prep/extract_msih_features.py"),
            "--input",str(d["base"]),"--splits",str(d["splits"]),"--image-root",str(d["images"]),
            "--checkpoint",str(c["clip"]),"--output",str(d["heads"]),"--device",c["device"]]]
    if stage=="attributes":
        command=py+[str(c["root"]/"methods/papers/TZSHML/build_attributes.py"),
            "--classes",str(d["splits"]/"classes.json"),
            "--vectors",str(path("GLOVE_VECTORS",c["weights"]/"glove.840B.300d.txt")),
            "--output",str(d["attributes"])]
        alias_key="ATTRIBUTE_ALIASES_"+dataset.upper()
        if os.environ.get("ZS_CMR_"+alias_key):
            command += ["--aliases",str(path(alias_key,""))]
        return [command]
    if stage=="formats":
        return [py+["-m","tools.data_access","prepare","--models",*models,"--datasets",dataset,
            "--data-root",str(c["data"]),"--checkpoint",str(c["clip"]),"--device",c["device"]]]
    return []

def status(datasets):
    c=settings(); result={}
    for ds in datasets:
        d=dataset_paths(ds)
        required=[d["base"]/"report.json",d["splits"]/"classes.json",d["splits"]/"labels_task.npy",
                  *[d["splits"]/f"fold_{f}.npz" for f in (1,2,3)],c["clip"]]
        missing=[str(p) for p in required if not p.is_file()]
        result[ds]=dict(missing=missing,heads=(d["heads"]/"report.json").is_file(),
                        global_features=(d["global_features"]/"report.json").is_file(),
                        inner_checks=(c["checks"]/ds).is_dir(),attributes=d["attributes"].is_file())
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("status","fetch","base","splits","features","formats","attributes"))
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    p.add_argument("--models",nargs="+",choices=("MSIH","JFSE","MDVAE","DePro","PuXIM","TZSHML","ZSDH_ACC"),
                   default=["MSIH","JFSE","MDVAE","DePro","PuXIM","TZSHML","ZSDH_ACC"])
    p.add_argument("--manifest",type=Path,default=path("RESOURCE_MANIFEST",settings()["root"]/"config/resources.local.json"))
    p.add_argument("--execute",action="store_true")
    a=p.parse_args(argv);c=settings()
    if a.stage=="status":
        print(json.dumps(status(a.datasets),ensure_ascii=False,indent=2));return
    plan=dict(stage=a.stage,datasets=a.datasets,execute=a.execute,commands=[
        command for ds in a.datasets for command in commands(a.stage,ds,a.models)])
    if a.stage=="fetch":
        plan.update(manifest=str(a.manifest),files=resource_entries(a.manifest))
    if a.stage=="splits":
        plan.update(source=str(c["split_source"]),policy="优先复用或导入；缺失时按固定参数重建并核对数组内容")
    print(json.dumps(plan,ensure_ascii=False,indent=2))
    if not a.execute:return
    if a.stage=="fetch":fetch(a.manifest);return
    if a.stage=="splits":
        for ds in a.datasets:install_splits(ds)
        return
    for command in plan["commands"]:
        subprocess.run(command,cwd=c["root"],check=True)

if __name__=="__main__":main()
