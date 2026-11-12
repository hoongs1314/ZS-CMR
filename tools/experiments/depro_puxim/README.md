# DePro / PuXIM 共享接口

共用图文读取、固定三折、训练编排、编码、共享 ITQ 和评价。具体适配见各方法目录的 ADAPTATION.md。入口为 run.py；supplement.py 进行补充评价，run_retry.py 和 recovery.py 保存既有恢复逻辑。批处理脚本包含历史批次路径，使用前核对，不自动启动。

CPU 核心测试：`python -B -m unittest discover -s tools/experiments/depro_puxim -p test_core.py -v`。

评价中断后，可从仓库根目录运行 `python -m tools.experiments.depro_puxim.resume_evaluation --output <原运行目录> --device cuda:1`。入口保留已有码长结果，仅补缺失评价，先备份已有逐查询文件，不重新训练。
