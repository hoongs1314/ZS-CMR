"""指南 4.2 的独立补充评价；复用当前表示和公共评分器，不重新拟合。"""
from pathlib import Path

import numpy as np

from evaluation.feature_io import sha, write_json
from tools.runtime.config import settings, PROTOCOL, MANIFEST_ID


def check_path(dataset, fold):
    return settings()['checks'] / dataset / f'fold_{fold}.npz'


def load_checks(dataset, fold, labels, split):
    """按协议返回历史检查名单或 v2 排除行"""
    if PROTOCOL == "v1":
        from tools.data_access.checks import validate_checks
        return validate_checks(dataset, fold, labels, split)["check"], check_path(dataset, fold)
    return split["excluded"], check_path(dataset, fold)


def evaluate_supplement(features, labels, split, checks, scorer, device, output):
    """按当前协议选择补评查询与候选库"""
    from .feature_io import positions
    from tools.data_access.gzsl_v2 import evaluation_view
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seen, unseen = split["seen_columns"], split["unseen_columns"]
    report = dict(complete=False, protocol=PROTOCOL, manifest_id=MANIFEST_ID, directions={})
    write_json(output / "results.json", report)
    for direction, qm, gm in [("I2T","image","text"),("T2I","text","image")]:
        # 扩展查询按全局行号对齐 排除池永远不参与拟合
        qrows, q = split["query"], features["query_"+qm]
        if PROTOCOL == "v2":
            qrows = np.r_[qrows, split["excluded"]]
            q = np.concatenate([q, features["excluded_"+qm]])
        g = features["gallery_"+gm]

        def measure(name, qr, gr, column=None):
            """按指定行和相关性列调用同一并列计分器"""
            if not len(qr):
                return dict(status="no_queries",queries=0,gallery_count=len(gr),metrics=None)
            ql, gl = labels[qr], labels[gr]
            s, u = seen, unseen
            if column is not None:
                ql, gl = ql[:,[column]], gl[:,[column]]
                s, u = np.array([],dtype=int), np.array([0])
            metrics, arrays = scorer(q[positions(qrows,qr)], g[positions(split["gallery"],gr)], ql, gl, s, u, device)
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError("补充评价出现非有限值")
            target = output / (direction+"_"+name+"_per_query.npz")
            np.savez_compressed(target,query_rows=qr,gallery_rows=gr,**arrays)
            return dict(status="complete",queries=len(qr),gallery_count=len(gr),metrics=metrics,
                        per_query=target.name,per_query_sha256=sha(target))

        entries = {}
        if PROTOCOL == "v1":
            # 原版 4.2 仅在独立补评里剔除训练行和检查行，主评图库保持原样
            gallery = split["gallery"]
            retained = gallery[~np.isin(gallery, np.union1d(split["train"], checks))]
            seen_q, unseen_q = (labels[qrows][:, cols].any(1) for cols in (seen, unseen))
            seen_g, unseen_g = (labels[gallery][:, cols].any(1) for cols in (seen, unseen))
            entries["pure_unseen_gallery"] = measure("pure_unseen_gallery", qrows[unseen_q & ~seen_q], gallery[unseen_g & ~seen_g])
            entries["exclude_train_and_checks"] = measure("exclude_train_and_checks", qrows, retained)
        else:
            for name, scope in (("pure_seen","pure_seen"),("pure_unseen_gallery","traditional"),("extended","extended")):
                qr, gr, _ = evaluation_view(split, scope)
                entries[name] = measure(name,qr,gr)
        qr, gr, _ = evaluation_view(split,"unseen_semantics")
        per_class = {str(c):measure("class_"+str(c),qr[labels[qr,c].astype(bool)],gr,c) for c in unseen}
        entries["per_unseen_class"] = per_class
        scores = [v["metrics"]["unseen_semantics"]["map_all"] for v in per_class.values() if v["queries"]]
        if PROTOCOL == "v2":
            entries["macro_map_all"] = float(np.mean(scores)) if scores else None
        report["directions"][direction] = entries
        write_json(output / "results.json", report)
    report["complete"] = True
    write_json(output / "results.json", report)
    return report
