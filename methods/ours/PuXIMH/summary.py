"""先在折内平均种子，再对三折等权平均；同一模型的三种检索输出各有独立记录。"""
import json
from pathlib import Path

import numpy as np

from evaluation.feature_io import write_json
from tools.runtime.config import DATASETS
from .quantization import BITS


def summarize(root, datasets=DATASETS, folds=None, seeds=None, target=None):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    seeds = list(cfg["seeds"] if seeds is None else seeds)
    with_hamming = "pure_hamming" in cfg.get("comparisons", []) or (
        "comparisons" not in cfg and cfg.get("method") == "PuXIMH-full-v2")
    current = cfg.get("representation_layout") == "bits_subdirs" or with_hamming
    formats = [("continuous", "continuous_cosine", "continuous")]
    for b in BITS:
        formats.append((f"adc{b}", "PQ-ADC", f"bits{b}/adc" if current else f"adc{b}"))
        if with_hamming:
            formats.append((f"hamming{b}", "pure_hamming", f"bits{b}/hamming"))
    report = []
    from tools.runtime.config import folds_for
    selected = {ds: list(folds_for(ds,folds)) for ds in datasets}
    all_folds = all(sorted(selected[ds]) == list(folds_for(ds)) for ds in datasets)
    if cfg.get("protocol") != "v2":
        raise ValueError("不能汇总旧协议产物")
    for ds in datasets:
        for name, group, subdir in formats:
            records = []
            for fold in selected[ds]:
                scores = []
                for seed in seeds:
                    base = root / ds / f"fold{fold}" / f"seed{seed}" / subdir
                    if name == "continuous":
                        result = json.loads((base / "results.json").read_text(encoding="utf-8"))
                        if not result["complete"]:
                            raise ValueError(f"连续评价未完成: {base}")
                        scores.append(result["directions"])
                    else:
                        identity = json.loads((base / "representation.json").read_text(encoding="utf-8"))
                        if not identity["complete"] or identity["comparison_group"] != group:
                            raise ValueError(f"编码协议或完成状态不符: {base}")
                        scores.append(json.loads((base / "directions.json").read_text(encoding="utf-8")))
                records.append(scores)
            for direction, scopes in records[0][0].items():
                for scope in scopes:
                    for metric in ("map_all", "p50", "map50"):
                        raw = [[s[direction][scope][metric] for s in f] for f in records]
                        means, deviations = [], []
                        for values in raw:
                            if any(x is None for x in values):
                                means.append(None)
                                deviations.append(None)
                                continue
                            if not np.isfinite(values).all():
                                raise ValueError("非有限汇总指标")
                            means.append(float(np.mean(values)))
                            deviations.append(float(np.std(values, ddof=1)) if len(seeds) > 1 else None)
                        ready = sorted(selected[ds])==list(folds_for(ds)) and None not in means
                        report.append(dict(dataset=ds, representation=name, comparison_group=group,
                            hamming_main_table_eligible=group == "pure_hamming", direction=direction,
                            group=scope, metric=metric, mean=float(np.mean(means)) if ready else None,
                            folds=selected[ds], fold_means=means, fold_sd=float(np.std(means, ddof=1)) if ready else None,
                            fold_seed_scores=raw, seed_sd_per_fold=deviations))
    output = Path(target) if target else root / "summary.json"
    temp = output.with_suffix(".partial")
    write_json(temp, dict(complete=True, complete_scope="requested datasets/folds/seeds",
        all_fold_summary_complete=all_folds, datasets=list(datasets), folds=selected, seeds=seeds,
        comparison_groups=list(dict.fromkeys(x[1] for x in formats)), results=report))
    temp.replace(output)
