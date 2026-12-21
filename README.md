# notes-site

[notes.liangyue.site](https://notes.liangyue.site) 的源码：面向计算机专业新生的中文知识库，从 CS 基础课程讲到大语言模型的训练与推理系统。站点基于 [Quartz v5](https://quartz.jzhao.xyz) 搭建。

## 本地运行

需要 Node.js 22 或更高版本。

```bash
npm ci
npx quartz plugin install
npx quartz build --serve
```

然后打开 http://localhost:8080 。

## 目录

| 路径 | 内容 |
| --- | --- |
| `kb/` | 笔记原文。改内容只改这里 |
| `content/` | 由 `./sync_kb.sh` 从 `kb/` 生成，不要手改 |
| `quiz/` | 站点自己的样式和脚本：逐节阅读、收藏、高亮、收听、选择题 |
| `quartz.config.yaml` | 站点配置 |

## 参与

发现错误或想补充内容，欢迎提 PR，流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可

- 笔记内容（`kb/`、`content/`）：[CC BY-NC-SA 4.0](LICENSE-CONTENT)
- 代码：MIT，继承自 Quartz，见 [LICENSE.txt](LICENSE.txt)
