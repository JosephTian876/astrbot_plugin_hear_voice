感谢贡献！本仓库采用 [MIT License](https://github.com/JosephTian876/astrbot_plugin_hear_voice/blob/main/LICENSE)，提交 PR 即表示同意按该协议共享你的改动。常用命令与仓库约定可参考 [AGENTS.md](https://github.com/JosephTian876/astrbot_plugin_hear_voice/blob/main/AGENTS.md)。

## 改动说明

<!-- 简述解决了什么问题或新增了什么功能，如有相关 Issue 可写 Fixes #123。 -->

## 验证情况

- [ ] `git diff --check` 与 `python scripts/check_tracked_privacy.py`
- [ ] `python -m compileall -q main.py hear_voice tests`
- [ ] `python -m pytest -q`（含 `tests/test_docs_and_hygiene.py`）

## 隐私与兼容（可选）

- 是否涉及 `_conf_schema.json` 或事件 extra 契约（`_hear_voice_*` / `_gemini_stt_*` / `astrbot_stt_transcripts`）变化：
- 确认未包含真实 API Key、代理凭据、本机路径或私人语音内容，且保持全仓零 `logging` 与归档 `<= 16 MiB`。
