# ZS-CMR：零样本跨模态检索

项目提供公共数据准备、固定三折、资源配置、方法对接与评价代码。当前公共环境为 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、CUDA 运行库 12.1、NumPy 1.26.4；完整版本和安装命令见[公共初始化](docs/configuration/runtime_setup.md)。文献附加依赖与改造由各方法文档维护。

从[公共初始化](docs/configuration/runtime_setup.md)开始，按[数据说明](docs/configuration/datasets.md)
取得原始数据并运行处理代码，再按[方法对接](docs/configuration/method_integration.md)连接目标文献。

| 目录          | 内容               |
|-------------|------------------|
| config/     | 配置示例与固定数据内容签名    |
| methods/    | 文献、自研方法和独立入口     |
| tools/      | 公共数据和实验工具        |
| evaluation/ | 公共评价接口           |
| docs/       | 使用文档             |
| runs/       | 本机实验产物，不随 Git 提供 |
| archive/    | 归档源码和实验资产        |

科学协议以[固定实验指导方案](零样本跨模态检索固定实验指导方案.md)为准，文档职责见[文档索引](docs/README.md)
。服务器归档资源见[资产说明](docs/configuration/server_layout.md)。原始数据、权重和实验产物不随 Git 下载。
