# 文档索引

## 项目配置与使用

configuration/ 维护当前有效的初始化、资源配置、方法对接及源码同步说明，不记录某次实验的执行过程或成绩。

| 文档                                          | 内容                  |
|---------------------------------------------|---------------------|
| [v1 固定三折](configuration/protocol_v1.md) | 默认协议、索引、运行和归档 |
| [公共初始化](configuration/runtime_setup.md)     | 公共环境、配置加载与初始化顺序     |
| [数据说明](configuration/datasets.md)           | 原始来源、处理命令、资源目录与保留规则 |
| [方法对接](configuration/method_integration.md) | 方法适配职责、输入契约和公共接口    |
| [服务器资产](configuration/server_layout.md)     | 归档资源的当前位置与使用方式      |
| [Git 同步](configuration/git_workflow.md)     | 本地修改、提交与服务器同步       |

[v2 划分规划](configuration/protocol_v2_plan.md)仅作方案记录，不安排实现或实验。

## 运行记录

records/ 保存具体批次的方案、执行条件、结果和问题。记录反映对应批次，不作为当前安装或运行步骤。

| 文档                                                    | 内容                           |
|-------------------------------------------------------|------------------------------|
| [后置哈希接入方案](records/posthoc_hashing_proposal.md)       | 2026-11-16 批次的候选方案、接入决策与实施范围 |
| [后置哈希首轮验证](records/posthoc_hashing_pilot_20261116.md) | 2026-11-16 小规模运行条件与结果        |

## 其他文档职责

项目范围与目录导航见[项目首页](../README.md)；科学协议由[固定实验指南](../零样本跨模态检索固定实验指导方案.md)
维护；评价程序接口见[评价说明](../evaluation/README.md)。各方法 ENVIRONMENT.md 和 ADAPTATION.md 分别维护该方法依赖和当前适配。

新增说明按用途放入对应目录，同一规则只维护一处。原作者文档和既有方法运行记录保留在所属方法目录。
