# AGENTS.md

面向协作者与编码助手的精简开发说明（`astrbot_plugin_hear_voice`）。

## 常用验证命令

```bash
git diff --check
python scripts/check_tracked_privacy.py --selftest
python scripts/check_tracked_privacy.py
python -m compileall -q main.py hear_voice tests
python -m pytest -q
```

## 测试建议

- 优先复用现有测试；修 Bug 补 1 个精准回归用例，新功能补 1–3 个核心行为测试。
- 涉及 SSRF/本地路径校验、密钥脱敏、主备引擎切换、音频预检或事件 extra 契约时按具体风险补齐测试；请勿写凑数 mock 或削弱既有断言。

## 仓库约定

- 只改本次任务相关文件，避免无关格式化或大改；不要提交 `*_SUMMARY.md`、`REPORT.md`、`hvstt_*`、`*.db` 等临时产物。
- 严禁提交真实 API Key、代理凭据、私网 IP、私人语音转写或本机绝对路径。
- 保持 `tests/test_docs_and_hygiene.py` 全部约束：全仓零 `logging`、非测试零 `print()`、零 `__del__`；版本与文档同步；保留 `.gitattributes` 的 `export-ignore` 规则与 MIT 许可，归档 `<= 16 MiB`。
