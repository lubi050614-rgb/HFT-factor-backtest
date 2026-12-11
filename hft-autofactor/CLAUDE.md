# 项目开发、分工与验收（hft-autofactor）

## 1. Claude 与 Codex 分工
- **Claude（主会话）** 负责需求理解、统计与实验设计、现有实现调研、明确目标/输入输出/边界条件/修改范围/验收用例，并在 Codex 完成后做最终审查与验证。
- **Codex（本地 CLI）** 负责重型编码任务（多文件实现、测试套件编写、大规模重构、需要反复跑 pytest/ctest 的修复循环、批量文档追加）。通过与 Gemini 共用的全局脚本派发（复用 ChatGPT 订阅额度，不用 API key）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "$env:USERPROFILE\.gemini\config\skills\codex-delegate\scripts\invoke-codex.ps1" -WorkDir "d:\Project\ETF\hft-autofactor" -PromptFile "$env:TEMP\codex_task.md" -OutputFile "$env:TEMP\codex_result.md"
  ```
- 首次或失败时先自检：同一脚本加 `-Check`，应显示 `Logged in using ChatGPT`，否则让用户执行一次 `codex login`。
- 只读分析/代码审查用 `-Sandbox read-only` 或 `-Review`；追加修复用 `-ResumeLast`。
- 小改动（约 30 行内）、纯分析、统计设计与判断由 Claude 直接处理。
- 单个子任务最多向 Codex 追加 2 轮；仍失败则 Claude 自己诊断或向用户报告阻塞。**Codex 运行期间，Claude 不得编辑同一批文件。**

## 2. 任务书格式（写入 `$env:TEMP\codex_task.md`，UTF-8）
Goal / Scope（可改、禁改文件）/ Constraints / Verification（Codex 结束前必须运行的确切命令）。
参考模板：`.delegation/TEMPLATE.md`；已排队的任务放在 `.delegation/tasks/`。

## 3. 验收（Claude 必做）
1. 读 `codex_result.md`，查看 `git status` 与 `git diff`（只看必要 hunk）。
2. **自己再跑一次**验收命令，不只信 Codex 的报告。
3. 报告实际运行的命令、结果和未验证项。
4. 由用户提交，Codex 不得 commit/push。

## 4. 本项目硬规则（Codex 同样适用，见 AGENTS.md）
`/data/sse`、`/data/szse` 只读；`max_workers<=4`；不用 GPU；`docs/knowledge/` 只追加；
功能冻结（不新增 GP/PySR 算子、搜索算法、LLM 编排）；不得触碰被锁定的 holdout（只能经 `evaluate_holdout`）。
