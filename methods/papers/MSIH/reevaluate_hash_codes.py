"""复用哈希码，隔离 AP 分母差异并增加分域近似对照；不加载模型或训练。"""
# v1.1 重评只调用本项目指标模块，跳过模型构建与训练；历史入口保持原样。
import sys as _v11_sys
if '--reevaluate-v11' in _v11_sys.argv:
    from pathlib import Path as _v11_Path
    import runpy as _v11_runpy
    _v11_sys.argv.remove('--reevaluate-v11')
    _v11_runpy.run_path(str(_v11_Path(__file__).with_name('reevaluate_v11.py')), run_name='__main__')
    raise SystemExit(0)

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

NAMES = ("overall", "seen_semantics", "unseen_semantics", "pure_seen", "pure_unseen", "mixed")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def top_indices(scores, allowed=None, k=50):
    # 分数为精确整数；全局行号已升序，构造唯一键以固定 Hamming 并列顺序。
    n = scores.shape[1]
    keys = scores.to(torch.int64) * (n + 1) + torch.arange(n, 0, -1)
    if allowed is not None:
        keys = keys.masked_fill(~allowed, torch.iinfo(torch.int64).min)
        k = min(k, int(allowed[0].sum())) if allowed.shape[0] == 1 else k
    return keys.topk(min(k, n), dim=1, sorted=True).indices


def ap_values(hits, total):
    h = hits.to(torch.float64)
    numerator = (h.cumsum(1) / torch.arange(1, h.shape[1] + 1) * h).sum(1)
    found = h.sum(1)
    author = numerator / found.clamp_min(1)
    original = numerator / total.clamp(min=1, max=h.shape[1]).to(torch.float64)
    return original.numpy(), author.numpy(), found.numpy()


def summarize(values, total_zero, no_hits):
    return {key: {"map": float(np.mean(v)) if v else None, "queries": len(v),
                  "zero_positive_queries": total_zero[key],
                  "no_top50_hits": no_hits[key]} for key, v in values.items()}


def evaluate(query_codes, gallery_codes, ql, gl, seen, unseen, batch=32):
    q = torch.from_numpy(query_codes.astype(np.float32))
    g = torch.from_numpy(gallery_codes.astype(np.float32))
    qlab = torch.from_numpy(ql.astype(np.float32))
    glab = torch.from_numpy(gl.astype(np.float32))
    qs, qu = ql[:, seen].any(1), ql[:, unseen].any(1)
    gu = torch.from_numpy(gl[:, unseen].any(1))
    assert min(int(gu.sum()), int((~gu).sum())) >= 50
    old = {k: [] for k in NAMES}
    author = {k: [] for k in NAMES}
    zero = {k: 0 for k in NAMES}
    misses = {k: 0 for k in NAMES}
    domain = {"closed": [], "open": []}
    dz = dict.fromkeys(domain, 0)
    dm = dict.fromkeys(domain, 0)
    for start in range(0, len(q), batch):
        end = min(len(q), start + batch)
        scores = q[start:end] @ g.T
        rank = top_indices(scores)
        selected_labels = glab[rank]
        full_total = None
        for mode, cols in (("overall", np.arange(ql.shape[1])),
                           ("seen_semantics", seen), ("unseen_semantics", unseen)):
            query_labels = qlab[start:end][:, cols]
            hits = (query_labels[:, None, :] * selected_labels[:, :, cols]).sum(2) > 0
            total = (query_labels @ glab[:, cols].T > 0).sum(1)
            if mode == "overall":
                full_total = total
            before, after, found = ap_values(hits, total)
            for j, row in enumerate(range(start, end)):
                if mode == "seen_semantics" and not qs[row]:
                    continue
                if mode == "unseen_semantics" and not qu[row]:
                    continue
                groups = [mode]
                if mode == "overall":
                    groups.append("mixed" if qs[row] and qu[row] else
                                  ("pure_unseen" if qu[row] else "pure_seen"))
                for key in groups:
                    old[key].append(float(before[j]))
                    author[key].append(float(after[j]))
                    zero[key] += int(total[j] == 0)
                    misses[key] += int(found[j] == 0)
        # 沿用 any-unseen 样本归属；域内查询和检索库隔离，保留完整任务标签。
        is_unseen = torch.from_numpy(qu[start:end])
        allowed = gu[None, :] == is_unseen[:, None]
        dr = top_indices(scores, allowed)
        dh = (qlab[start:end, None, :] * glab[dr]).sum(2) > 0
        dt = ((qlab[start:end] @ glab.T > 0) & allowed).sum(1)
        _, da, df = ap_values(dh, dt)
        for j, row in enumerate(range(start, end)):
            key = "open" if qu[row] else "closed"
            domain[key].append(float(da[j]))
            dz[key] += int(dt[j] == 0)
            dm[key] += int(df[j] == 0)
    return {"original_unified": summarize(old, zero, misses),
            "author_unified": summarize(author, zero, misses),
            "author_domain_approx": summarize(domain, dz, dm)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/full_experiment"))
    parser.add_argument("--output", type=Path, default=Path("runs/author_metric_reeval"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.input / "plan.json").read_text())
    expected = sorted(plan["inputs"])
    assert len(expected) == 45
    rows = []
    start = time.time()
    for idx, name in enumerate(expected, 1):
        job = args.input / name
        metrics = json.loads((job / "metrics.json").read_text())
        ds, fold_s, bit_s = name.rsplit("_", 2)
        fold, bits = int(fold_s[4:]), int(bit_s[:-3])
        split_dir = Path(plan["splits_root"]) / (ds + "_gzsl_v2")
        assert digest(split_dir / "labels_task.npy") == metrics["fingerprint"]["labels"]
        assert digest(split_dir / f"fold_{fold}.npz") == metrics["fingerprint"]["fold"]
        fingerprint = {f: digest(job / f) for f in ["hash_codes.npz", "metrics.json", "run.json"]}
        target = args.output / (name + ".json")
        if target.exists():
            result = json.loads(target.read_text())
            assert result["fingerprint"] == fingerprint
            assert result["script_sha256"] == digest(__file__)
        else:
            labels = np.load(split_dir / "labels_task.npy", allow_pickle=False)
            with np.load(split_dir / f"fold_{fold}.npz", allow_pickle=False) as z:
                split = {k: z[k] for k in z.files}
            with np.load(job / "hash_codes.npz", allow_pickle=False) as z:
                codes = {k: z[k] for k in z.files}
            assert np.array_equal(codes["query_rows"], np.sort(split["query"]))
            assert np.array_equal(codes["gallery_rows"], np.sort(split["gallery"]))
            ql, gl = labels[codes["query_rows"]], labels[codes["gallery_rows"]]
            result = {"job": name, "dataset": ds, "fold": fold, "bits": bits,
                      "fingerprint": fingerprint, "script_sha256": digest(__file__),
                      "device": "cpu", "directions": {}}
            for direction, qm, gm in [("I2T", "image", "text"), ("T2I", "text", "image")]:
                scores = evaluate(codes["query_" + qm], codes["gallery_" + gm], ql, gl,
                                  split["seen_columns"], split["unseen_columns"])
                for metric, before in scores["original_unified"].items():
                    reference = metrics[direction][metric]
                    assert before["queries"] == reference["queries"]
                    assert before["zero_positive_queries"] == reference["zero_positive_queries"]
                    assert abs(before["map"] - reference["map"]) < 1e-10, (name, direction, metric, before, reference)
                    assert scores["author_unified"][metric]["map"] + 1e-12 >= before["map"]
                result["directions"][direction] = scores
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(target)
        for direction, protocols in result["directions"].items():
            for protocol, values in protocols.items():
                for metric, value in values.items():
                    rows.append({"dataset": ds, "fold": fold, "bits": bits,
                                 "direction": direction, "protocol": protocol, "metric": metric, **value})
        print(f"{idx}/45 {name} verified; elapsed {time.time()-start:.1f}s", flush=True)
    with (args.output / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    keys = sorted({(r["dataset"],r["bits"],r["direction"],r["protocol"],r["metric"]) for r in rows})
    for key in keys:
        group = [r for r in rows if (r["dataset"],r["bits"],r["direction"],r["protocol"],r["metric"]) == key]
        assert len(group) == 3
        values = [r["map"] for r in group]
        summary.append(dict(zip(("dataset","bits","direction","protocol","metric"),key),
                            completed_folds=3,mean=statistics.mean(values),std=statistics.stdev(values)))
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "protocol.json").write_text(json.dumps({
        "status": "complete", "jobs": 45, "result_rows": len(rows), "summary_rows": len(summary),
        "source": str(args.input.resolve()), "script_sha256": digest(__file__),
        "training": "unchanged; reuse saved hash_codes.npz",
        "author_ap": "sum of precisions at relevant ranks within top50 / number of relevant hits within top50; zero hits=0",
        "original_unified": "unchanged original GZSL metric, recomputed and matched within 1e-10",
        "author_unified": "same unified gallery, queries, labels, stable ranking; only AP denominator changes",
        "author_domain_approx": "pure-seen queries/gallery vs any-unseen queries/gallery; full task-label relevance; original author sample assignment unavailable",
        "tie_break": "ascending global row_index",
    }, indent=2))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
