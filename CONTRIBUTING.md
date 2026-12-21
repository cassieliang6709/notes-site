# 参与贡献

1. Fork 本仓库，从 `main` 新建分支。
2. 改笔记：编辑 `kb/` 下的文件，再运行 `./sync_kb.sh` 重新生成 `content/`，两处一起提交。
3. 改样式或脚本：改 `quiz/` 或 `quartz.config.yaml`。
4. 本地运行 `npx quartz build --serve`，在浏览器里确认页面正常。
5. 向 `main` 提 PR，写清改了什么、为什么。CI 会自动构建一遍。

提交 PR 即表示你同意自己的改动按本仓库的许可发布：笔记内容 CC BY-NC-SA 4.0，代码 MIT。
