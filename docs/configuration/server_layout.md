# 服务器资产

源码结构见[项目首页](../../README.md)，公共数据结构见[数据说明](datasets.md)。

| 位置                             | 内容              |
|--------------------------------|-----------------|
| archive/server_legacy/{方法或批次}/ | 归档训练配置、日志、模型和特征 |
| archive/deployment_packages/   | 部署压缩包           |
| runs/                          | 当前实验输出和维护记录     |

当前方法源码从 methods/ 进入。连续重评 --source-root 可以设为 "$ZS_CMR_ROOT/archive/server_legacy"
。归档配置保留实际执行时的路径，重用时需要显式适配当前资源位置。归档源码快照不作为当前初始化入口。
