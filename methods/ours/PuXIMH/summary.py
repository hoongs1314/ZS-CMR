import json
import numpy as np
from evaluation.api import write_json
from tools.runtime.config import DATASETS
from .quantization import BITS
from .run_experiment import SEEDS


def summarize(root):
    report = []
    for ds in DATASETS:
        for representation in ("continuous", *(f"adc{b}" for b in BITS)):
            folds = []
            for fold in (1, 2, 3):
                scores = []
                for seed in SEEDS:
                    base = root / ds / f"fold{fold}" / f"seed{seed}" / representation
                    if representation == "continuous":
                        result = json.loads((base / "results.json").read_text())
                        assert result["complete"]
                        scores.append(result["directions"])
                    else:
                        scores.append(json.loads((base / "directions.json").read_text()))
                folds.append(scores)
            for direction, groups in folds[0][0].items():
                for group in groups:
                    for metric in ("map_all", "p50", "map50"):
                        values = np.array([[s[direction][group][metric] for s in fold] for fold in folds])
                        means = values.mean(axis=1)
                        report.append(dict(dataset=ds, representation=representation, direction=direction,
                            group=group, metric=metric, mean=float(means.mean()), fold_means=means.tolist(),
                            fold_sd=float(means.std(ddof=1)), seed_sd_per_fold=values.std(axis=1, ddof=1).tolist()))
    write_json(root / "summary.json", {"complete": True, "seeds": SEEDS, "results": report})
