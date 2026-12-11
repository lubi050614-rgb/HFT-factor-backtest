# 项目开发、分工与验收（ETFbacktest）

## 1. Gemini 与 Codex 分工
- **Gemini（主会话）** 负责需求理解、算法分析、目录与现有实现调研、明确目标/输入输出/边界条件/修改范围和验收用例，并在编码完成后做最终审查与验证。
- **Codex（本地 CLI）** 负责重型编码任务（多文件功能实现、核心撮合/回放/回测模块改动、大规模重构、测试套件编写）。派发时通过全局脚本执行（自动复用 ChatGPT 订阅额度）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "$env:USERPROFILE\.gemini\config\skills\codex-delegate\scripts\invoke-codex.ps1" -WorkDir "d:\Project\ETFbacktest" -PromptFile "$env:TEMP\codex_task.md" -OutputFile "$env:TEMP\codex_result.md"
  ```
- 小改动或纯分析类问题由 Gemini 直接处理；单个子任务最多向 Codex 重试 2 轮，且禁止并发修改同一批文件。

## 2. 项目验收要求（与 AGENTS.md 保持一致）
1. 执行覆盖改动的测试或编译检查。
2. 涉及行情回放且有样本数据时，运行 `replay_etf.py` 的命令行入口，核对最优买卖价、成交笔数和成交量。
3. 测试失败时，根据失败命令、日志及预期与实际结果修复并复测。最终报告实际运行的命令、结果及未验证项。
