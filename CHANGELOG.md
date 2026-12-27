# 更新日志

## 0.5.0

### 新增：直发与引用音频文件（`File`）转写
- **配置开关 `handle_audio_files`（识别音频文件，默认 `true`）**：向后兼容开启直发与 `Reply` 引用消息中的音频文件附件识别（并同步暴露于 CEP v2 快捷面板，共 11 项安全热更新配置），覆盖 `.mp3` / `.wav` / `.m4a` / `.flac` / `.ogg` / `.opus` / `.aac` / `.amr` / `.silk` / `.slk` / `.wma`（并补充 `.wma` 本地白名单与转码支持），严格排除 `.html` / `.zip` / `.mp4` / `.bin` 及非纯音频 `.webm`。
- **异步安全引用提取与下载前体积门控**：对 `File` 组件仅检查 `file_` / `url` / `name` 与元数据，绝不在事件循环内触发 AstrBot 同步 `File.file` 属性；存在 `file_size` 时在下载前即按 `max_audio_mb` 拦截超限文件，并在非 OneBot 平台安全支持 `await comp.get_file()` 回退。
- **受信任平台文件直链与 OneBot 文件 URL 刷新**：支持在保持全局 `allow_remote_audio_url=false` 的前提下安全下载平台 `File.url` 与 OneBot 刷新返回的文件直链（全程保留私网/回环 SSRF 拦截、DNS 固定解析、重定向校验与流式字节上限）；当 `File.url` 缺失或返回 HTTP `401`/`403`/`404`/`410` 时，自动按群聊/私聊优先调用 OneBot `get_group_file_url` / `get_private_file_url`（必要时经 `get_msg` 补全引用消息 `file_id`），优先于 `get_file` 兜底。
- **阶段 1 区分前缀与阶段 2 精准占位清理**：音频文件转写结果以 `[音频文件 <name>]: ...` / `[引用音频文件 <name>]: ...` 写入消息链并在 `astrbot_stt_transcripts` 导出 `component_kind` 与 `filename`；阶段 2 `_clean_req_audio_attachments()` 精准移除已转写音频文件对应的 `[File Attachment(?: in quoted message)?: name <name>, path ...]`（含 `Audio File Attachment` / `unavailable` 变体）及对应 `req.audio_urls` 条目，同时保留同轮非音频文档附件。

## 0.4.0

### 陪伴生态协同增强
- **可选语音前缀极简情绪微标（`inline_emotion_tag`）**：新增可选配置项（默认 `false`，并同步暴露于 CEP v2 快捷面板），开启后在 Gemini `rich` 模式下为 `[语音消息]:` / `[引用语音消息]:` 前缀嵌入 4–12 字极简语气微标（如 `[语音消息（哽咽/轻声）]: 没事`），使 `private_companion` 群聊潜水缓冲与 `memory_companion` 在 30 秒临时块过期后仍可保留说话人情绪线索；同时始终在 `astrbot_stt_transcripts` 与 CEP `audio.transcribe` 返回中导出结构化 `emotion_tag` 字段，纯转写引擎或无人声绝不编造微标。
- **手机端与 WebChat 录音格式扩容**：本地安全路径白名单 `_ALLOWED_LOCAL_EXTS`、魔数探测与 FFmpeg 转码链新增 `.webm` 与 `.3gp`（含 `audio/3gpp` / `audio/3gpp2` / `video/webm` MIME 映射）。
- **放宽 CEP `audio.transcribe` 超时预算（`cep_transcribe_timeout_sec`）**：注册超时由固定 `20s` 提升为可配置默认 `45s`（范围 `10–180s`），确保移动端长语音及主失败切回退通道完整走完。

### 插件市场合规与独立化加固
- **全仓零 `import logging`（含 `tests/` 与 `tests/stubs/`）**：清除全部 6 个测试/桩文件中的标准库 `logging` 导入，改用纯 Python 轻量内存日志捕获器，并将 AST 合规门禁扩展至全仓所有 `.py` 文件。
- **独立化薄日志垫片（`hear_voice/_log.py`）**：核心包统一经 `_log.py` 路由至 `astrbot.api.logger`（脱离 AstrBot 时平滑回落无依赖 `NullLogger`）。
- **规范化持久化目录**：`transcript_cache.py` 切换为官方 `StarTools.get_data_dir("astrbot_plugin_hear_voice")`（独立运行回落 `HEAR_VOICE_DATA_DIR` 或内存模式），不再手拼 `plugin_data`。
- **消除事件循环阻塞**：`cep_bridge.get_status()` 通过 `TranscriptCache.stats_async()` 异步查询 SQLite，`update_settings()` 通过 `asyncio.to_thread` 保存配置；新增 `.gitattributes` 排除重型架构图与测试目录，移除过窄的 `support_platforms: [aiocqhttp]` 声明。

## 0.3.1

### 修复与合规
- **AstrBot 插件市场日志与静态合规**：全仓库生产代码（`main.py` 与 `hear_voice/*.py`）严格统一使用 `from astrbot.api import logger`，零 `import logging` / `logging.getLogger` / `print()` / `__del__`，并由 `tests/test_docs_and_hygiene.py` AST 护栏持续守护；版本号升级至 `0.3.1` 供插件市场全新提交。
- **非阻塞转写回显（`show_transcript=True`）**：保持旁路 `context.send_message` 发送转写回显与非唤醒安全回退机制，避免污染 `event._has_send_oper` / `event.response_handled` / `event._result` / `event.is_stopped()`，确保 AstrBot 核心 LLM 与 `private_companion` 正常回复。
- **文档与版本同步**：保持无版本号的通用高清系统架构总览图（`docs/architecture.png`），同步更新 `metadata.yaml`、`README.md`、`hear_voice/cep_bridge.py` 回退版本号及相关离线测试。

## 0.3.0

### 新增
- 新增可选 **CEP v2 通用能力面板与 `audio.transcribe` 服务桥接 (`hear_voice/cep_bridge.py`)**：按需对接「我会永远陪着你」陪伴小屋第 7 Tab「语音理解」（`understanding.voice`）与语音模型卡（`models.voice`）能力槽位，提供主备通道状态体检、9 项安全配置热更新与转写缓存清理（绝不暴露密钥或本机原始路径）；未安装陪伴插件时自动静默降级，零额外依赖。
- 新增高清系统架构总览图 (`docs/architecture.png`) 并同步更新 `README.md`。

### 修复与合规
- **AstrBot 插件市场日志规范合规**：清理全部 6 个内部模块（`audio_resolver.py`、`cep_bridge.py`、`engine.py`、`hook_pipeline.py`、`stt_provider.py`、`transcript_cache.py`）中的 `import logging` / `logging.getLogger` 回退分支，全仓库生产代码严格统一使用 `from astrbot.api import logger`，并在 `tests/test_docs_and_hygiene.py` 新增 AST 静态合规护栏测试。
- **非阻塞转写回显（`show_transcript=True`）**：将转写回显提示改为经由 `_send_notify_pass_message()`（`context.send_message` 旁路发送），不再 `yield event.plain_result(...)`，保持 `event._has_send_oper`、`event.response_handled`、`event._result` 与 `event.is_stopped()` 全程未污染，确保开启 `show_transcript` 时 AstrBot 原生核心 LLM 与 `private_companion` 均可正常回复；当 `context.send_message` 不可用时仅对非唤醒消息执行安全回退，绝不吞掉显式 `@Bot` 轮次。

## 0.2.0

### 新增
- 新增用户可配的 **思考强度 (`thinking_effort`)** 配置，默认 **`"follow"`（跟随模型提供商设置）**，绝不强行降级所选模型；支持显式覆盖为 `"minimal"` / `"low"` / `"medium"` / `"high"`，自动映射到 Gemini 原生 `generationConfig.thinkingConfig` 或 OpenAI 兼容 `reasoning_effort`。
- 新增 **SHA-256 持久化转写缓存 (`hear_voice/transcript_cache.py`)**：内存 LRU + SQLite（WAL）双层缓存，重复或二次引用同一语音 0ms 命中，零重复转码与 API 费用。
- 新增 **跳过引用机器人自己发出的语音 (`skip_self_quoted_voice`)**，避免群友引用机器人刚发出的 TTS 语音时重复转写阻塞管线。
- 新增 **上传前自动压缩大体积 WAV (`compress_wav_before_upload`)**：当检测到 `ffmpeg` 时将较大未压缩 WAV 压缩为轻量 16kHz 32kbps MP3 再做 Base64 上传（体积缩减约 12 倍），同时完整保留原始无损 WAV 供 DeepSeek ASR 与 HTTP 400 重试使用。

### 修复与优化
- **并发与性能**：单条消息多语音改用受限并发 `asyncio.gather`；重构 `SttHttpTransport` 改为按次返回 `(data, error)`，根除多并发下共享 `last_error` 的竞态条件。
- **KV-Cache 安全**：阶段 2 彻底停止原地修改历史 `req.contexts`，所有临时声学上下文严格限定在 `req.extra_user_content_parts` 中以 `_no_save=True` 注入。
- **OpenAI 兼容（`input_audio`）完整适配**：自动将 `ogg` 等非 `wav`/`mp3` 音频转码为 MP3，补齐 `input_audio.format` 400 自动 WAV 重试识别，完整透传 Provider `custom_headers` 与思考配置。
- **消除口语误杀**：将 `is_provider_error_text` 由英文关键词黑名单改为结构化 JSON/HTML/状态码错误检测，避免自然口语中提及 `permission denied` / `deprecated` / `quota exceeded` 被误丢弃。
- **格式与陪伴联动修复**：收紧 SILK 魔数识别为 `#!SILK` 避免误判带 `SILK` 字样的 MP3 ID3 标签；放行 `.slk` 与受控目录内的魔数验证无后缀音频；修复与 `private_companion` 多语音时的重复临时块注入，并跨防抖合并保留阶段 2 声学线索。

## 0.1.0

### 新增
- 正式重命名并升级为独立插件仓库 `astrbot_plugin_hear_voice`（**我听得见语音**），全面重构包结构为 `hear_voice/`，日志前缀统一为 `[HearVoice]`，与旧版 `astrbot_plugin_gemini_stt` 零命名冲突。
- 新增 **DeepSeek 官方 ASR（`POST /v1/tools/asr`）** 完整支持（`hear_voice/deepseek_client.py` & `hear_voice/audio_resolver.py`）：
  - 支持 `normalize_deepseek_asr_url` 将空字符串、`https://api.deepseek.com`、`https://api.deepseek.com/v1` 自动规范化为 `https://api.deepseek.com/v1/tools/asr`，并完整保留自定义代理 `/tools/asr` 路径。
  - 支持自动识别 16-bit PCM WAV（`8k/16k/22.05k/24k/32k/44.1k/48k` Hz，含 `pysilk` 解码直出 WAV）与 Ogg Opus 直传；其他格式自动异步调用 `ffmpeg` 转码为 `16kHz` 单声道 `pcm_s16le` WAV，若 WAV 体积超出 `8 MiB` 自动回退 `libopus` Ogg，并严格校验 `<= 120s` 与 `<= 8 MiB` 硬限制。
- 新增 **主/备双槽多引擎自由组合与故障自动切换引擎**（`hear_voice/engine.py`）：
  - 统一抽象 `SttEndpointSpec`、`resolve_engine_kind` 与共享 HTTP 重试/脱敏传输层 `SttHttpTransport`，同时支持 `gemini`、`deepseek_asr` 与 `openai_whisper` 三种引擎。
  - 主通道与回退通道均支持通过 `_special: select_provider` 复用任意 AstrBot Provider（如 `gemini-vision-main` 或 `deepseek/deepseek-flash`）或填写独立接口配置；主识别失败（不可重试 `4xx`、重试耗尽 `429`/`5xx`/超时或 HTTP 200 错误载荷）时记录脱敏告警并立即切换回退通道。
  - 当最终由 `deepseek_asr` / `openai_whisper` 等纯转写引擎成功产出时，即使 `output_mode="rich"` 也仅输出纯净 `[语音消息]: <原话>`，绝不编造 6 项声学模板，也不注入空的临时分析 `TextPart`。
- 调整默认失败策略 **`on_stt_fail="pass"`**：主备均失败时仅记录脱敏警告日志并静默放行下游插件，不向 QQ 群/私聊发送报错提示；保留 `notify_pass` / `block` / `notify` 为显式可选模式。
- 导出双前缀事件 `extra` 契约：同时写入 `_hear_voice_*`（含 `_hear_voice_engine_used`、`_hear_voice_fallback_used`）与兼容别名 `_gemini_stt_*` 及 `astrbot_stt_transcripts`，无缝兼容 `astrbot_plugin_private_companion` 与 `astrbot_plugin_memory_companion`。
- 更新可选标准 STT Provider 适配器 `hear_voice_stt`（`hear_voice/stt_provider.py`），统一委托主/备切换引擎执行转写。
