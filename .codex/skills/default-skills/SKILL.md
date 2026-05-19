---
name: default-skills
description: |
  安装或更新 GE 仓 Codex 默认 skills。当用户提到缺失、安装、更新 gitcode-pr、gitcode-issue、api-doc-generator、gitcode-pipeline，或安装默认/必备 skills 时使用。
---

# Default Skills

## 安装步骤

1. 读取 `.codex/skills/default-skills/scripts/install-default-skills.sh`，确认 `DEFAULT_SKILLS` 列表。
2. 执行 `.codex/skills/default-skills/scripts/install-default-skills.sh` 安装或更新 skills。
3. 检查 `.codex/skills/_remote/` 是否存在 `DEFAULT_SKILLS` 中列出的 skill。
4. 如果脚本因网络失败，可手动克隆 `https://gitcode.com/cann-agent/skills.git`，再将对应 skill 拷贝到 `.codex/skills/_remote/` 并创建同级符号链接。

## 默认 skills 使用场景

### gitcode-issue

- 查看/读取 issue：查看 issue、看看 issue、读取 issue、打开 issue、issue 详情、issue 是什么。
- GitCode URL：`gitcode.com/**/issues/**`、`cann/ge/issues`、issue 链接。
- 直接说编号：`issue 123`、`#123`、`问题123`。
- 查看评论：issue 评论、评论内容。

### gitcode-pr

- 创建/提交 PR：创建 PR、提个 PR、发 PR、做个 PR、帮我 PR、生成 PR、pull request、merge request。
- 推送代码到远程：push 代码、推代码、提交到远程、推送到 GitCode。
- PR 模板/描述：PR 模板、PR 描述、PR 格式。
- 获取 PR 改动：查看 PR 变更、PR 文件列表、PR diff。
- 获取 PR 评论或讨论：PR 评论、discussions、查看讨论。
- 删除 PR 评论：删除评论、移除评论、delete comment。

### api-doc-generator

用于生成对外 API 文档。当用户提到生成接口文档、生成接口说明、增加接口说明、增加接口文档时使用。

### gitcode-pipeline

- 触发流水线、启动 CI、跑流水线、触发 pipeline。
- 查看流水线状态、流水线结果、CI 状态、pipeline 状态。
- 等待流水线结果、盯流水线、盯 CI、看一下 PR 的 CI。
- 流水线失败、CI 失败、pipeline 失败。
