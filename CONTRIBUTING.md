# 协作规范

五个任务包先在群里认领，再直接 clone 主仓库，在认领包对应分支开发。张海容负责登记、接口变更、合并和统稿。每包维护自己的代码、运行目录及素材，修改公共接口前在群里同步。接受 GitHub 仓库协作者邀请后即可推送。各包分支名见[分工说明](docs/分工说明.md)。

```bash
git clone https://github.com/HRzhangStat/pj3-image-classification.git
cd pj3-image-classification
git switch -c feature/a-data
bash scripts/check.sh
git add <本包文件>
git commit -m "feat(data): 补充数据统计"
git push -u origin feature/a-data
```

PR 标题标注包号，如 `[A] 数据统计与划分复核`。描述写复现命令、验证结果、变更和产物路径。用 `git fetch origin` / `git merge origin/main` 同步主线，最后由组长 review 并合并。组长基于认领包交付的素材更新报告章节。
