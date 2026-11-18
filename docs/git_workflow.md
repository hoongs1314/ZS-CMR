# 源码修改与同步

本地仓库是源码修改入口。完成代码和文档后在本地提交，经 Git 远端同步至服务器。服务器用于运行，不通过文件复制覆盖源码。

## 本地提交和推送

在项目根目录检查差异，仅暂存本次修改的明确文件路径，不将本机配置、数据、权重或无关文献准备文件纳入提交。

```bash
git status --short
git diff
git add -- <本次修改的文件路径>
git diff --cached --stat
git commit -m "说明本次具体改动"
git push origin main
```

## 服务器同步

```bash
cd ~/codes/ZS-CMR
git status --short
git fetch origin
git merge --ff-only origin/main
git rev-parse HEAD
source config/env.sh
```

同步前处理已有源码修改，保留独有内容并在本地整合。不要使用 reset --hard 或 git clean 覆盖未提交内容。只包含已提交到本地的重复改动时，也先保存再整理，随后使用快进同步。

两端 HEAD 应一致。源码提交不会包含数据目录迁移、依赖安装或实验输出；这些资源按各自文档管理。Shell 脚本通过 .gitattributes 固定 LF 换行，可在 Linux 加载。
