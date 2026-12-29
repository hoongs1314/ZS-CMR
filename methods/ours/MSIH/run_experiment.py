"""以单方法、单码长、单折为单位规划或执行 MSIH 自研方法。"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__" and not __package__:
    # 避免直接运行脚本时本目录的 coverage.py 遮蔽同名第三方包。
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, str(ROOT))

from methods.ours.MSIH.selection import (
    DATASETS, METHODS, REQUIRE_BASE, SEED, WIDTHS, checkpoints, grid,
)


def options(argv=None):
    """解析运行范围。默认只输出计划，必须显式选择训练阶段。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "inner", "formal"), default="plan")
    parser.add_argument("--method", choices=METHODS, default="Budget16")
    parser.add_argument("--protocol", choices=("v1",), default="v1")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--bits", type=int, choices=WIDTHS, required=True)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--device", default=os.getenv("ZS_CMR_DEVICE", "cuda:0"))
    parser.add_argument("--output", type=Path, help="本次单折的新输出目录")
    parser.add_argument("--cache", type=Path, help="本库已验签的冻结输入目录，默认使用原始特征流")
    parser.add_argument("--cache-extra", type=Path, help="分片缓存里 images 和 texts1 所在目录")
    parser.add_argument("--baseline", type=Path, help="同折同码长 Base26 内层目录")
    parser.add_argument("--inner", type=Path, help="正式重训对应的本方法内层目录")
    parser.add_argument("--batch", help="当前阶段已登记的采集批次键")
    parser.add_argument("--method-id", help="已登记的方法 ID，默认使用方法名小写")
    parser.add_argument("--delivery", type=Path, help="登记的本阶段采集根目录")
    a = parser.parse_args(argv)
    if os.getenv("ZS_CMR_PROTOCOL", "v1") != a.protocol:
        parser.error("当前环境与固定 v1 协议不符")
    a.method_id = a.method_id or a.method.lower()
    if a.cache_extra is not None and a.cache is None:
        parser.error("--cache-extra 需要同时提供 --cache")
    if a.mode == "plan":
        return a
    if not __debug__:
        parser.error("实验代码需要启用原有数值检查，请勿使用 -O")
    if not (a.batch and a.output and a.delivery):
        parser.error("执行阶段需要 --batch、--output 和 --delivery")
    if a.output.exists():
        parser.error("输出目录已存在，禁止覆盖")
    if (a.mode == "formal") != (a.inner is not None):
        parser.error("只有正式阶段需要指定 --inner")
    if (a.method in REQUIRE_BASE) != (a.baseline is not None):
        parser.error("仅 Budget16、Pair16、Keep16 的内层和正式阶段需要 --baseline")
    return a


def main(argv=None):
    """按阶段分派。规划路径不导入训练模块、不读取样本、不创建文件。"""
    args = options(argv)
    if args.mode == "plan":
        print(json.dumps(dict(
            method=args.method, method_id=args.method_id, bits=args.bits, dataset=args.dataset,
            fold=args.fold, protocol=args.protocol, seed=args.seed, class_names=False,
            checkpoints=checkpoints(args.dataset), scales=grid(args.method, args.bits),
            requires_base26=args.method in REQUIRE_BASE, supplement=args.bits == 32,
            input_mode="cache" if args.cache else "stream",
        ), ensure_ascii=False, indent=2))
        return

    # 文献代码的 trainer、models、adapter 仍使用其目录内的绝对导入。
    sys.path.insert(0, str(ROOT / "methods" / "papers" / "MSIH"))
    from methods.ours.MSIH.training import run_fold
    run_fold(args)


if __name__ == "__main__":
    main()
