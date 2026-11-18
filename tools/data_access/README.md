# 公共数据工具

来源、目录和完整命令统一见[数据说明](../../docs/configuration/datasets.md)。

- prepare_datasets.py：整理原始样本、标签和文本。
- make_fixed_splits.py：固定参数生成三折，落盘前核对内容签名。
- fixed_splits.py：标签、类别映射和索引内容身份。
- cli.py：按需导出方法输入。
- legacy/：旧工具接口；公共初始化使用上述入口。

python -m tools.runtime.prepare 默认显示计划，--execute 执行准备。
