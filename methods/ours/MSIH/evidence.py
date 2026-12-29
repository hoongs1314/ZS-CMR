"""关联固定划分、源码、内层选择和逐折原始输出。"""
import hashlib
import json
from pathlib import Path
import sys

from tools.runtime.config import REPOSITORY, split_dir
from .emit_fold import emit_fold
from .selection import checkpoints, choose, grid

HERE = Path(__file__).resolve().parent
INNER = "内层配置选择"
FORMAL = "正式"
TIES = "exact Hamming ties; expected AP"


def digest(path):
    """流式计算原文件签名。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    """独占创建严格 JSON，保留原始分数和缺测。"""
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(raw + "\n")


def signatures(a):
    """核对本方法、实际公共依赖、固定检查名单与评分实现。"""
    root = REPOSITORY
    paper = root / "methods/papers/MSIH"
    paths = [
        root / "零样本跨模态检索固定实验指导方案.md", root / "docs/configuration/protocol_v1.md",
        root / "config/checks" / a.dataset / f"fold_{a.fold}.npz",
        root / "evaluation/metrics/hashing.py", root / "evaluation/supplement.py",
        root / "evaluation/api.py", root / "tools/runtime/evaluate_hash.py",
        root / "tools/runtime/config.py", root / "tools/data_access/fixed_splits.py",
        root / "tools/data_access/gzsl_v1.py", root / "methods/papers/CSD/metric.py",
        paper / "main_gzsl.py", paper / "gzsl_data.py", paper / "adapter.py",
        paper / "models/model_head_select_g.py", paper / "models/transformer.py",
        paper / "trainer/trainer_g_folder.py", paper / "trainer/base_trainer_generalization_folder.py",
        paper / "feature_prep/extract_msih_features.py", root / "methods/papers/_shared/clip_inputs.py",
        root / "methods/papers/_shared/vendor_clip/model.py",
        root / "methods/papers/_shared/vendor_clip/simple_tokenizer.py",
        *sorted(HERE.glob("*.py")), *sorted((HERE / "capacity").glob("*.py")),
    ]
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def metadata(a, source, rows):
    """记录实际的训练输入、模型配置、运行命令及源码指纹。"""
    return dict(
        method=a.method, dataset=a.dataset, fold=a.fold, bits=a.bits, protocol=a.protocol,
        seed=a.seed, stage=INNER if a.mode == "inner" else FORMAL, class_names=False,
        batch=a.batch, method_id=a.method_id, fingerprint=source.fingerprint,
        fit_rows_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        device=a.device, command=sys.argv, files=signatures(a),
        input_mode="cache" if a.cache else "stream",
        points=checkpoints(a.dataset), scales=grid(a.method, a.bits),
        auxiliary=None if a.method == "Base26" else "CSJoint",
    )


def read_inner(folder, method, run, baseline=None):
    """只接收相同协议、输入、源码、折次和宽度的完整内层结果。"""
    prev = json.loads((folder / "run.json").read_bytes())
    identity = ("dataset", "fold", "bits", "protocol", "seed", "class_names", "fingerprint", "files")
    if prev["method"] != method or prev["stage"] != INNER or any(prev[k] != run[k] for k in identity):
        raise ValueError("内层来源与当前训练条件不匹配")
    path = folder / "checks.json"
    if digest(path) != prev["checks_sha256"]:
        raise ValueError("内层记录签名不符")
    chosen = choose(method, run["bits"], run["dataset"], json.loads(path.read_bytes()), baseline)
    if chosen != prev["selection"] or prev.get("baseline") != baseline:
        raise ValueError("内层选择或原版对照已变化")
    return chosen, digest(folder / "run.json")


def validate_scores(score, queries, gallery):
    """要求双方向、全部口径和完整候选库同时到齐。"""
    if set(score) != {"I2T", "T2I"}:
        raise ValueError("缺少检索方向")
    for items in score.values():
        if len(items) != 9 or items["overall_any_label"]["queries"] != queries:
            raise ValueError("查询或评分口径不完整")
        for name, values in items.items():
            if name != "harmonic" and values["gallery_count"] != gallery:
                raise ValueError("候选库数量错误")


def finish_inner(a, run, checks, baseline):
    """先核对完整网格，再按原档号发布各候选的双向结果。"""
    out = a.output
    run["selection"] = choose(a.method, a.bits, a.dataset, checks, baseline)
    write(out / "checks.json", checks)
    run["checks_sha256"] = digest(out / "checks.json")
    if signatures(a) != run["files"]:
        raise ValueError("内层运行期间源码或检查名单变化")
    prefix = {k: run[k] for k in ("method", "dataset", "bits", "fold", "protocol", "seed")}
    index = split_dir(a.dataset) / f"fold_{a.fold}.npz"
    if digest(index) != run["fingerprint"]["fold"]:
        raise ValueError("内层运行期间折文件变化")
    pending = []
    for check in checks:
        epoch = check["epoch"]
        code = out / f"codes{epoch}.npz"
        signed = {**run["files"], index.as_posix(): run["fingerprint"]["fold"], code.name: digest(code)}
        for test in check["tests"]:
            scale = test["scale"]
            validate_scores(test["scores"], 1000, 5000)
            folder = out / "candidates" / f"e{epoch}_s{scale}"
            folder.mkdir(parents=True, exist_ok=False)
            record = dict(prefix, manifest_id=run["fingerprint"]["manifest_id"], representation="binary_hamming",
                          ties=TIES, input_sha256=signed, epoch=epoch, scale=scale, complete=True,
                          main_complete=True, directions=test["scores"])
            write(folder / "results.json", record)
            write(folder / "run.json", dict(run, epoch=epoch, scale=scale, code_field=f"v{scale}"))
            pending.append((folder, f"汉明 E{epoch} S{scale}"))
    write(out / "run.json", run)
    for folder, mode in pending:
        emit_fold(a.delivery, "MSIH", a.batch, a.method_id, mode,
                  folder / "results.json", folder / "run.json", stage=INNER)


def finish_formal(a, run, source):
    """直接调用仓库的正式汉明评分，32 位补评也完成后才发送成功通知。"""
    from tools.runtime import evaluate_hash as scorer

    out = a.output
    label = "MSIH-" + a.method
    # 评分器使用 CLI 和方法白名单；仅在本次调用内注册有符号码的标识。
    old_argv, old_methods = sys.argv, scorer.MSIH_METHODS
    try:
        scorer.MSIH_METHODS = (*old_methods, label)
        sys.argv = ["evaluate_hash", "--source", str(out / "hash_codes.npz"), "--dataset", a.dataset,
                    "--fold", str(a.fold), "--splits", str(split_dir(a.dataset)), "--device", a.device,
                    "--output", str(out / "evaluation"), "--seed", str(a.seed), "--method", label]
        scorer.main()
    finally:
        sys.argv, scorer.MSIH_METHODS = old_argv, old_methods

    result = out / "evaluation/results.json"
    record = json.loads(result.read_bytes())
    expected = dict(method=label, dataset=a.dataset, bits=a.bits, fold=a.fold, seed=a.seed,
                    manifest_id=run["fingerprint"]["manifest_id"], protocol=a.protocol,
                    main_complete=True, complete=True, representation="binary_hamming", ties=TIES)
    if any(record[k] != v for k, v in expected.items()) or signatures(a) != run["files"]:
        raise ValueError("正式结果身份、评分状态或代码签名不符")
    if (record["supplementary"]["status"] == "complete") != (a.bits == 32):
        raise ValueError("补充评分状态不符")
    if run["fingerprint"]["fold"] not in record["input_sha256"].values():
        raise ValueError("正式评分索引变化")
    validate_scores(record["directions"], len(source.split["query"]), len(source.split["gallery"]))
    evidence = ("last.pt", "hash_codes.npz", "selection.json", "formal.jsonl",
                "evaluation/I2T_per_query.npz", "evaluation/T2I_per_query.npz", "evaluation/results.json")
    run["evidence"] = {k: digest(out / k) for k in evidence}
    write(out / "run.json", run)
    emit_fold(a.delivery, "MSIH", a.batch, a.method_id, "汉明", result, out / "run.json", stage=FORMAL)
