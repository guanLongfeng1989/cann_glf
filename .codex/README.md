# Codex Project Setup

本目录用于存放 GE 仓的 Codex 项目级辅助配置，作用类似 `.claude` 和 `.opencode` 中的 Agent 启动材料。

## 设计约定

- 项目指令仍以仓库根目录的 `AGENTS.md` 为准，不在 `.codex` 中重复维护。
- 项目共享的 Codex skill 放在 `.codex/skills/` 下。
- `settings.example.toml` 仅作为项目配置形态说明，不作为 Codex 权限白名单生效。
- 自动下载的远程 skill 放在 `.codex/skills/_remote/`，并通过同级符号链接暴露给 Agent 发现。
- `.codex/skills/_remote/` 和自动生成的符号链接不提交到仓库，避免把远程缓存混入代码。
- 不提交个人运行态文件，例如 token、会话历史、日志、缓存、模型配置等。

## 默认 skill

当前默认维护以下 GE 仓常用 skill：

- `gitcode-pr`
- `gitcode-issue`
- `api-doc-generator`
- `gitcode-pipeline`

安装或更新默认 skill：

```bash
bash .codex/skills/default-skills/scripts/install-default-skills.sh
```

该脚本参考 `.claude/skills/default-skills/scripts/install-default-skills.sh`，从 `https://gitcode.com/cann-agent/skills.git` 拉取公共 skill，并安装到 `.codex/skills/_remote/`。
