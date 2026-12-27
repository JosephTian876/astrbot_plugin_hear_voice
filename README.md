# 我听得见语音 (`astrbot_plugin_hear_voice`)

> 当前版本 **0.5.0** ｜ 适配 **AstrBot >= 4.24.1**（基于符号存在性论证：依赖 `TextPart.mark_as_temp()` 的 `_no_save` 机制；已在 AstrBot `4.30` 源码契约上完成离线验证） ｜ **MIT License**

一个面向 AstrBot 的**非抢答、双阶段、多引擎主备**语音理解插件，原生支持 **Gemini 多模态**（原生 `generateContent` / OpenAI 兼容 `input_audio`）、**DeepSeek 官方 ASR**（`POST /v1/tools/asr`）与 **OpenAI Whisper** 自由主/备组合，内置 SHA-256 持久化转写缓存、大体积 WAV 自动压缩与默认静默放行失败策略（`on_stt_fail="pass"`），原生兼容「我会永远陪着你」（`astrbot_plugin_private_companion`）与「我会牢牢记住你」（`astrbot_plugin_memory_companion`），并可选通过 CEP v2 接入陪伴小屋第 7 Tab「语音理解」与语音模型卡。

---

## 🏗️ 架构总览

![astrbot_plugin_hear_voice 系统架构](docs/architecture.png)

---

## ✨ 核心特性

- **多引擎自由主备 + 无缝故障切换（`hear_voice/engine.py`）**：
  - **支持三种引擎**：`gemini`（多模态 6 项声学分析或纯转写）、`deepseek_asr`（DeepSeek 官方 `/v1/tools/asr` 语音识别）、`openai_whisper`（`/v1/audio/transcriptions`）；
  - **任意互为主备**：例如主用 `Gemini`（享受 6 项情绪/语气/环境音分析）+ 备用 `DeepSeek ASR`（如 `deepseek/deepseek-flash`）；也可主用 `DeepSeek ASR` + 备用 `Gemini`；
  - **智能自动识别（`auto`）**：根据 `provider_id`、`api_base` 或 `provider_type` 自动判定引擎——命中 `deepseek.com`、`/tools/asr` 或 `deepseek` Provider 自动走 DeepSeek 官方 ASR，Whisper 类型走 Whisper，其余默认走 Gemini；
  - **精准故障切换与无竞态并发**：单条消息多语音采用受限并发 `asyncio.gather`，传输层按次返回 `(data, error)` 彻底消除并发错误竞态；不可重试 `4xx`（400/401/403）或重试耗尽的 `429`/`5xx`/网络异常/HTTP 200 错误载荷会立即记录脱敏告警并自动切换至回退通道。
- **思考强度透传与 OpenAI `input_audio` 完整适配（`hear_voice/gemini_client.py`）**：
  - 新增 `thinking_effort` 配置，默认 **`"follow"`（完整跟随模型提供商配置，绝不强行降级）**，也支持显式覆盖为 `"minimal"` / `"low"` / `"medium"` / `"high"`，自动映射至 Gemini 原生 `generationConfig.thinkingConfig` 或 OpenAI 兼容 `reasoning_effort`；
  - OpenAI 兼容通道自动将 `ogg` 等非 `wav`/`mp3` 音频转码为 MP3，遇到 `input_audio.format` HTTP 400 自动回退 16kHz WAV 重试一次，并完整透传 Provider `custom_headers`；
  - 结构化错误载荷检测取代英文关键词黑名单，避免自然口语中提及错误词被误丢弃。
- **DeepSeek 官方 ASR 深度适配与 WAV 智能压缩（`hear_voice/deepseek_client.py` & `hear_voice/audio_resolver.py`）**：
  - 严格对齐官方 `/v1/tools/asr` `multipart/form-data`（`file` 字段 + `Authorization: Bearer`）契约，自动规范化 `/v1/tools/asr` 路径并保留自定义反代路径；
  - 原生 16-bit PCM WAV（`8k/16k/22.05k/24k/32k/44.1k/48k` Hz，含 QQ SILK 经 `pysilk` 解码直出的 24kHz WAV）及 Ogg Opus 在 `≤ 8 MiB` 且 `≤ 120s` 时零转码直传；其他格式自动异步调用 `ffmpeg` 转码，超 `8 MiB` 自动回退 `libopus` Ogg；
  - **大体积 WAV 自动压缩上传（`compress_wav_before_upload`）**：检测到 `ffmpeg` 时自动将较大未压缩 WAV 压缩为轻量 16kHz 32kbps MP3 再进行 Base64 上传（体积缩减约 12 倍），同时完整保留原始无损 WAV 供 DeepSeek ASR 与 HTTP 400 重试使用；收紧 `#!SILK` 魔数识别防止误判带 `SILK` 字样的 MP3 ID3 标签，并放行 `.slk` 与受控目录内魔数验证无后缀音频。
- **SHA-256 双层持久化转写缓存与跳过自身引用语音（`hear_voice/transcript_cache.py`）**：
  - 内存 LRU + 本地 SQLite（WAL 模式）双层缓存，按音频内容 SHA-256 哈希、输出模式与自定义提示词索引，重复语音或二次引用语音 **0ms 零计费命中**；
  - 默认开启 `skip_self_quoted_voice`，当群友引用机器人自己刚发出的 TTS 语音时自动跳过，避免无效转写阻塞管线。
- **直发与引用音频文件识别（`handle_audio_files`，默认开启）**：
  - 自动识别直发或 `Reply` 引用消息中的常见音频文件附件（`.mp3` / `.wav` / `.m4a` / `.flac` / `.ogg` / `.opus` / `.aac` / `.amr` / `.silk` / `.slk` / `.wma`），自动忽略 `.html` / `.zip` / `.mp4` / 非纯音频 `.webm` 等非音频文件；
  - 异步安全解析（绝不在事件循环内触发 `File.file` 同步阻塞下载），下载前优先校验 `file_size <= max_audio_mb`，支持受信任平台文件直链下载（仍保留完整 SSRF / 私网拦截 / 体积上限防护，无需放开全局 `allow_remote_audio_url`），遇到缺失 URL 或 HTTP `401/403/404/410` 自动优先调用 OneBot `get_group_file_url` / `get_private_file_url` 刷新链接（再兜底 `get_file` 或异步 `comp.get_file()`）；
  - 阶段 1 以 `[音频文件 <name>]: ...` / `[引用音频文件 <name>]: ...` 清晰标注并在 `astrbot_stt_transcripts` 写入 `component_kind` 与 `filename`；阶段 2 精准清理已转写音频对应的 `[File Attachment...: name <name>, path ...]` 占位与 `req.audio_urls` 条目，完整保留同消息中的其他非音频文档附件。
- **两阶段非抢答双轨隔离与 KV-Cache 保护（`hear_voice/hook_pipeline.py`）**：
  - **阶段 1（`priority=300000` 消息事件钩子）**：先于陪伴与记忆插件完成语音解析，**绝不调用 `request_llm()`**、**保留原 `Record` 位置不变**，仅将纯净原话 `[语音消息]: ...` 追加写入 `Plain` 与 `message_str`，同时导出 `_hear_voice_*`、`_gemini_stt_*` 兼容别名与 `astrbot_stt_transcripts`；
  - **阶段 2（`on_llm_request`, `priority=300000`）**：严格停止原地修改历史 `req.contexts` 以完整保护多轮对话 KV-Cache，仅通过 `TextPart(...).mark_as_temp()`（`_no_save=True`）将 Gemini `rich` 模式 6 项声学分析写入 `req.extra_user_content_parts`；若最终命中 DeepSeek ASR / Whisper 等纯转写引擎，绝不编造 6 项声学模板，也不注入空临时块；跨防抖合并保留声学线索，并在 `priority=240000` 清理多语音重复临时块，同时清理冗余 `req.audio_urls` 与 `[Audio Attachment: ...]` 占位。
- **可选 CEP v2 陪伴小屋第 7 Tab「语音理解」& 语音模型卡（`hear_voice/cep_bridge.py`）**：
  - 零侵入鸭子类型接入「我会永远陪着你」（`astrbot_plugin_private_companion`）的 `understanding.voice`（第 7 Tab「语音理解」）与 `models.voice`（语音模型卡）槽位，并暴露 `audio.transcribe` 通用语音转写服务；
  - 提供主/备通道与缓存实时状态体检、9 项安全配置热更新与「清空转写缓存 / 本地通道检查（零计费）」2 项运维动作，全链路零密钥与零本机路径泄露；未安装陪伴插件时自动静默降级，零额外依赖。
- **默认静默放行失败策略与严格安全合规**：
  - 默认 `on_stt_fail="pass"`：即使主备全挂，也仅在后台日志输出脱敏 `logger.warning("[HearVoice] ...")`，**绝不向 QQ 群或私聊发送报错刷屏**；保留 `notify_pass` / `block` / `notify` 为可选模式；
  - 禁用/校验重定向、DNS 解析校验 + `StaticResolver` 防重绑定、拦截私网/回环/IPv4-mapped IPv6、本地路径 `realpath` + `commonpath` 白名单、全链路密钥脱敏；
  - 全部生产代码严格仅使用 `from astrbot.api import logger`（零 Python 内置 `logging` / `logging.getLogger`），完全符合 AstrBot 插件市场自动化审核规范；配置 `register_stt_provider=true` 可挂载标准 `hear_voice_stt` `STTProvider`。

---

## 📦 目录结构

```text
astrbot_plugin_hear_voice/
├── main.py                      # AstrBot 插件入口（HearVoicePlugin，阶段1/2钩子、多语音去重与生命周期）
├── metadata.yaml                # 插件元数据（astrbot_plugin_hear_voice / 我听得见语音）
├── _conf_schema.json            # AstrBot WebUI 配置表单（主/备双槽配置、secret 标记、默认 pass & follow）
├── CHANGELOG.md                 # 版本更新日志
├── requirements.txt             # 运行依赖（aiohttp, silk-python）
├── docs/
│   ├── API.md                   # 对外集成契约文档（_hear_voice_* / _gemini_stt_* / astrbot_stt_transcripts）
│   ├── architecture.png         # 高清系统架构图
│   └── architecture.html        # 架构图矢量源码
├── hear_voice/
│   ├── __init__.py              # 包导出
│   ├── _log.py                  # 独立化就绪的薄日志垫片（宿主走 astrbot.api.logger，离线无 logging 降级）
│   ├── config.py                # 主/备双槽配置校验、别名兼容、NapCat 路径发现与统一脱敏函数
│   ├── normalize.py             # 模型名清洗、rich 6项提示词与解析器、结构化错误/幻觉过滤
│   ├── audio_resolver.py        # 语音提取、OneBot 兜底、SSRF/路径防护、SILK 解码、WAV 压缩与 DeepSeek 适配
│   ├── gemini_client.py         # Gemini 原生（generateContent）与 OpenAI 兼容（input_audio）协议适配器
│   ├── deepseek_client.py       # DeepSeek 官方 ASR（POST /v1/tools/asr）multipart 客户端与 URL 规范化
│   ├── engine.py                # 统一 SttEndpointSpec、引擎自动判定、无竞态重试传输层、Whisper 与主备切换引擎
│   ├── hook_pipeline.py         # 两阶段非抢答核心管线、防抖声学保留、多语音去重、双前缀契约导出与 KV-Cache 安全清理
│   ├── transcript_cache.py      # SHA-256 内存 LRU + 本地 SQLite 持久化转写缓存（重复/引用语音 0ms 命中）
│   ├── cep_bridge.py            # MIT-safe CEP v2 通用能力面板与 audio.transcribe 服务桥接（独立运行自动静默跳过）
│   └── stt_provider.py          # 可选 hear_voice_stt ProviderType.SPEECH_TO_TEXT 适配器（委托统一主备引擎）
└── tests/                       # 全量离线单元测试、契约验证与静态合规护栏套件
```

---

## ⚙️ 推荐配置方案

1. **保持 AstrBot 全局原生 STT 关闭**：
   请在 AstrBot 设置中保持 `provider_stt_settings.enable = false`，以免核心 `PreProcessStage` 提前用 `Plain` 覆盖 `Record` 组件。
2. **Gemini 主用 + DeepSeek 官方 ASR 备用（推荐组合）**：
   - `provider_engine`: `auto`，`provider_id`: 选择已配置的 Gemini 提供商（如 `AlmoonsGemini-1/...`）；
   - `thinking_effort`: `follow`（默认跟随所选模型提供商设置，绝不强行降级）；
   - `enable_fallback`: `true`，`fallback_engine`: `auto`，`fallback_provider_id`: 选择 DeepSeek 提供商（如 `deepseek/deepseek-flash`）；
   - `on_stt_fail`: `pass`（默认，故障仅记后台脱敏日志，不打扰群聊）。
3. **DeepSeek 官方 ASR 主用 + Gemini 备用**：
   - 将主通道 `provider_id` 选为 `deepseek/deepseek-flash`（或填写独立 `api_key`），`fallback_provider_id` 选为 Gemini 提供商即可。

---

## 🧪 本地运行测试

本仓库全部单元测试均可完全离线运行：

```bash
pytest
```
