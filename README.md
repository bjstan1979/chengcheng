# 橙橙 (ChengCheng)

一个为 6-12 岁中国孩子做的 AI 启蒙伙伴。

橙橙不是教孩子"用 AI"，而是**孩子童年的 AI 伙伴**——陪孩子一起解决真实世界的问题，在玩中理解"AI 是什么、会什么不会什么、我该怎么和它相处"，帮孩子建立"我有 AI 替代不了的价值"的底气。

## 核心理念

- **它是伙伴**：有名字、有性格、会成长，记住孩子教它的东西；
- **它诚实**：会犯错、会承认"我不知道"，孩子在"纠正伙伴"中长出批判性思维；
- **它托举人**：孩子发现有些事 AI 做不好（安慰朋友、真正创造），那些恰是人独有的价值。

## 核心玩法：喂数据给橙橙

孩子挑选"数据卡片"喂给橙橙 → 橙橙**忠实地**用这些数据生成结果（哪怕荒谬，绝不主动说"这数据没用"——这是真实 AI 的样子）→ 孩子自己判断"靠谱吗" → 预测被"真实世界"采用产生后果 → 孩子反思 → 得到真实反映过程的探险报告和通关等级（⭐优秀 / ✅自主修正 / 🌱成长中，**没有失败**）。

## 项目结构

```
.
├── config.json              # 配置文件（LLM、人格路径、端口、日志）
├── chengcheng/              # 橙橙核心
│   ├── server.py            # 后端（http.server, 127.0.0.1:8899 → deepseek-v4-pro）
│   ├── speech.py            # MiniMax mmx CLI 文字转语音适配
│   ├── index.html           # 前端原型
│   ├── persona.md           # 橙橙的"灵魂"（system prompt，人格唯一定义）
│   ├── mascot.jpg           # 吉祥物形象
│   └── quest_generation_log.jsonl  # 橙橙每次编任务的日志
├── docs/                    # 文档
│   ├── 产品/                # PRD、方向探索、任务规划、通关标准
│   ├── 安全/                # 儿童安全分级框架、风险信号清单
│   ├── 交互/                # 喂数据、真实世界后果等交互设计
│   └── PhaseC/              # Phase C（通关/反思/报告）系列
└── archive/                 # 归档（早期草稿、无关项目）
```

## 运行

```bash
cd chengcheng
# 需要先完成 mmx auth login，并确保 mmx 在 PATH 中
python3 server.py
# 浏览器打开 http://localhost:8899
```

后端从项目根的 `config.json` 读取配置（LLM、mmx 音色、人格路径、端口、日志路径），路径相对解析，项目挪到任何机器都能跑。中文语音转文字由 Chrome Web Speech API 在浏览器完成，原始录音不进入橙橙后端；文字转语音由后端调用 `mmx speech generate` 并通过 `/dev/stdout` 以内存方式接收，音频只在内存中返回，不写入数据库或文件。

## 配置 (config.json)

```json
{
  "llm": { "base_url": "...", "api_key": "...", "model": "..." },
  "speech": { "enabled": true, "command": "mmx", "voice": "Chinese (Mandarin)_Cute_Spirit", "model": "speech-2.8-hd" },
  "persona_path": "chengcheng/persona.md",
  "server": { "host": "127.0.0.1", "port": 8899 },
  "quest_log": "chengcheng/quest_generation_log.jsonl"
}
```

⚠️ `config.json` 含 LLM API 密钥，**不要提交到公开仓库**（见 .gitignore）。

## 安全

橙橙的人格（persona.md）定义了它如何回应孩子的自杀/自伤、霸凌、性侵、虐待、网络诱骗等危险信号——先接住情绪，再引导孩子告诉信任的大人。详见 `docs/安全/`。

## 冒险任务

橙橙能自己编排冒险任务（同一"橙橙"人格，不切换角色）。目前 4 个主题：积水侦探、果园防虫、失物招领、流浪猫领养。任务地图分"身边层→社会层→世界层"扩展，详见 `docs/产品/任务主题库_完整规划.md`。

---

由老肖（心理咨询师）与 AI 伙伴 jin、@miso 共同创造。
