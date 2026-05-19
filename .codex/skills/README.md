# Codex Skills

本目录存放 GE 仓面向 Codex 的项目级 skills。

## 目录说明

- `default-skills/`：安装或更新 GE 仓默认公共 skills 的入口。
- `_remote/`：脚本自动下载的公共 skills 缓存目录，不提交。
- `gitcode-pr`、`gitcode-issue`、`api-doc-generator`、`gitcode-pipeline`：安装脚本生成的符号链接，不提交。

## 使用说明

优先使用仓库根目录 `AGENTS.md` 中定义的项目规范。涉及 GitCode PR、Issue、接口文档或流水线操作时，先确保默认 skills 已安装：

```bash
bash .codex/skills/default-skills/scripts/install-default-skills.sh
```
