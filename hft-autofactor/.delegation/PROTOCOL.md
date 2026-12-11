# Planner ⇄ Implementer protocol

沿用 Gemini 的做法：全局脚本 `invoke-codex.ps1` + prompt 文件 + 项目内分工文档。
权威说明见仓库根目录 `CLAUDE.md`（本文件只补充任务队列约定）。

## 约定
- 任务书存放：`.delegation/tasks/T###-name.md`（格式 `TEMPLATE.md`），直接作为 `-PromptFile`。
- 派发：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "$env:USERPROFILE\.gemini\config\skills\codex-delegate\scripts\invoke-codex.ps1" `
    -WorkDir "d:\Project\ETF\hft-autofactor" `
    -PromptFile "d:\Project\ETF\hft-autofactor\.delegation\tasks\T001-ledger-and-devtest-audit.md" `
    -OutputFile "$env:TEMP\codex_result.md"
  ```
- 追加修复：加 `-ResumeLast` 并换成 follow-up 任务书；每个子任务最多 2 轮。
- 一个任务 = 一个可评审的 diff（约 400 行内），否则拆分。
- 任务书只写结果、文件范围、可测验收，不逐行指定代码（省 token）。
- 工作区目前有未提交改动（`git status` 非空）：派发前让用户先提交或 stash，否则无法区分 Codex 的改动。
