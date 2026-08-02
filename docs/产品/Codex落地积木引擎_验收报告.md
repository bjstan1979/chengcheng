# Codex 落地积木引擎 · 验收报告

> 日期：2026-08-02
> 验收人：jin
> Codex 提交：b1b31b8（complete ChengCheng block quest engine）+ e0f07cc（stabilize）+ 6afb14c（积木DSL架构）

---

## 一、Codex 完成的工作

Codex 完成了积木 DSL 架构的完整落地：

### 1. 后端（server.py，+543 行）
- `ACTIVE_QUEST_BLOCK_TYPES` 扩展为 7 种积木：narrate/cards/inquiry/choice/debate/sort/create；
- 每种积木有独立的校验和归一化函数（_normalize_narrate/_normalize_cards/_normalize_inquiry/_normalize_choice/_normalize_debate/_normalize_sort/_normalize_create）；
- `/quest/design` 生成 `{opening, steps[]}` 结构；
- `/quest/step` 通用执行引擎（逐步推进，choice 支持分支跳转）；
- `_enrich_step`：inquiry/debate/create 需要运行时 LLM 生成内容；
- `_record_step_result`：各积木结果记录到 journey；
- prompt 改成"提供完整积木库"（含 7 种积木的说明和"根据任务性质选择积木"的引导）；
- JSON 结构示例改成包含 inquiry/choice 的示例。

### 2. 前端（index.html，+252 行）
- `designQuest` 从 `/quest/design` 获取 step，按 type 分发渲染；
- `renderQuestStep`：7 种积木各有独立渲染函数（renderNarrateStep/renderCardsStep/renderInquiryStep/renderChoiceStep/renderDebateStep/renderSortStep/renderCreateStep）；
- `advanceQuest`：统一的步骤推进入口；
- inquiry/debate：多轮对话，中间轮调后端获取 LLM 回复。

### 3. 测试（tests/）
- `test_quest_design.py`：211 行测试（大幅扩展）；
- `test_frontend_identity.py`：9 行新增。

---

## 二、验收结果

### ✅ 通过的部分

1. **后端 normalize 支持所有 7 种积木**：ACTIVE_QUEST_BLOCK_TYPES 已扩展，每种积木有独立的校验和归一化；
2. **前端渲染函数全部存在且正常工作**：renderInquiryStep/renderChoiceStep/renderDebateStep/renderSortStep/renderCreateStep 都是 function，debate 渲染正常（bubble 显示立场和提示，输入框显示）；
3. **任务引擎完整**：/quest/design 生成 {opening, steps[]}，/quest/step 逐步推进，choice 支持分支跳转；
4. **prompt 提供完整积木库**：含 7 种积木的说明和"根据任务性质选择积木"的引导；
5. **persona 保留长回复截断修复**：Codex 保留了我之前对 persona 的"控制长度、说完完整句子"的修复。

### ⚠️ 发现的问题：橙橙"创造性"和"字段完整性"的冲突

**橙橙"创造性"地用新积木，但生成的字段不完整，导致 normalize 失败，后端 fallback 到 narrate+cards。**

实测：zuowen 任务，橙橙生成了 `['narrate', 'cards', 'inquiry', 'choice', 'create', 'debate']`（用了 inquiry/choice/create/debate 四种新积木），但 inquiry/choice/create/debate 的字段都是空的（只有 type 和 step_id，没有 stance/prompt/concede_on 等），导致 normalize 失败，后端 fallback 到 narrate+cards。

**这是橙橙"创造性"和"字段完整性"的冲突**——它想发明新积木，但不知道怎么填字段。

---

## 三、修复建议

在 prompt 里给橙橙**更明确的字段说明**，让它知道每种积木需要填什么字段：

- **inquiry**：prompt（引导孩子提问）、max_turns（最多问几轮）、context（橙橙判断提问质量的内部标准）；
- **choice**：scenario（情境描述）、options（选项，含 leads_to 跳转到不同后续）；
- **debate**：stance（橙橙的立场）、prompt（引导孩子反驳）、max_turns、concede_on（橙橙让步的条件）；
- **create**：prompt（创作任务）、ai_example（橙橙的版本）、context（橙橙判断"什么是真正原创"的内部标准）；
- **sort**：prompt（引导语）、items（要分类的物品）、buckets（分类桶，含 correct_bucket 标记正确分类）。

这样橙橙"创造性"地用新积木时，能生成完整的字段，normalize 不会失败。

---

## 四、结论

Codex 完成了积木 DSL 架构的完整落地——后端 normalize 支持所有 7 种积木，前端渲染函数全部存在，任务引擎完整。但**橙橙"创造性"地用新积木时，生成的字段不完整，导致 normalize 失败**。需要在 prompt 里给橙橙更明确的字段说明，让它的"创造性"能真正落地。

**这是把橙橙从"执行者"升级为"设计师"的关键一步**——橙橙用手里的积木，为孩子设计"玩中学"的体验。Codex 已经把"积木库"和"播放器"做好了，现在需要让橙橙的"设计"能真正跑起来。
