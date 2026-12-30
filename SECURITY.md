# Security Policy / 安全策略

## 支持的版本

当前仅对 `main` 分支及最新发布版本提供安全修复。

## 如何报告安全漏洞

如果你发现涉及 API 密钥泄露/日志未脱敏、音频 URL 拉取 SSRF 绕过、本地音频路径越界读取或命令注入的安全漏洞，请**不要**在公开 Issue 或 Pull Request 中直接披露细节。

请通过 GitHub Private Security Advisory 私密上报：

- https://github.com/JosephTian876/astrbot_plugin_hear_voice/security/advisories/new

上报时请尽量包含复现步骤、影响范围与受影响版本号，切勿附带真实生产密钥或私人语音文件。

## 公开反馈脱敏提醒

在公开 Issue / PR 提交日志或配置片段前，请务必移除或脱敏所有 Gemini / DeepSeek / OpenAI API Key、代理地址凭据、私网 IP、本机路径与私人语音转写内容。
