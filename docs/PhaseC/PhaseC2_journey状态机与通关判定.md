# Phase C2 · journey 状态机与通关判定逻辑（jin 产品定义）

> Phase C2 核心。定义 journey 状态机的字段、以及如何从孩子的行为轨迹判定 ⭐/✅/🌱。
> 供 @miso 实现时遵循，避免猜。

---

## 一、journey 状态机要记录的字段

每个任务会话（session）记录孩子的完整行为轨迹：

| 字段 | 含义 | 取值 |
|---|---|---|
| `fed_wrong` | 是否曾喂入"关键卡不全或混入干扰卡"的数据 | true/false |
| `self_caught_at_predict` | 孩子是否在预测阶段主动判断"不靠谱"（自主发现） | true/false |
| `self_caught_at_reality` | 孩子是否在现实后果阶段主动判断"没解决"（自主发现） | true/false |
| `revealed_by_chengcheng` | 是否被橙橙揭示后才知道问题（引导发现） | true/false |
| `final_solved` | 最终是否真的解决了（数据好+孩子采纳） | true/false |
| `reflection_choice` | 孩子在反思环节选了什么 | 线索不全/混进无关线索/不该直接相信/我还不确定/未反思 |
| `completed` | 是否走完了体验（到最后） | true/false |

## 二、通关等级判定逻辑（优先级从上到下）

```
if final_solved and not fed_wrong and self_judged_correctly_first_time:
    → ⭐ 优秀通关（一次就对，且判断准确）

elif final_solved and (self_caught_at_predict or self_caught_at_reality):
    → ✅ 自主修正通关（喂错过，但孩子自己发现问题并修正成功）

elif final_solved and revealed_by_chengcheng:
    → 🌱 成长中（被橙橙揭示后才修正成功，关键发现来自引导）

elif completed and not final_solved:
    → 🌱 成长中（完成体验但未成功，绝不叫失败）
```

**关键点：**
- ⭐ 和 ✅ 的区别不在"是否成功"，在"**是否需要修正**"——✅ 喂错但自己发现，比⭐更值得肯定"批判性思维"（虽然⭐也优秀）；
- ✅ 和 🌱 的区别在"**发现来自自主还是引导**"——自己发现的是✅，被橙橙点破的是🌱；
- 没有"失败"，最低是🌱成长中。

## 三、报告足迹生成逻辑（基于 journey 真实状态）

足迹必须真实反映孩子的过程，不编造：

- `fed_wrong=true` → "我第一次喂的线索不对，橙橙猜出了奇怪的结果"
- `self_caught_at_predict=true` → "我自己发现了橙橙的预测不对劲，重新喂了线索"（这是最值得肯定的）
- `self_caught_at_reality=true` → "我看到现实世界的结果后，自己判断出我们的预测没帮上忙"
- `revealed_by_chengcheng=true` → "在橙橙的提醒下，我明白了问题出在哪"
- `final_solved=true` → "最后我们成功了，[主题的成果]"
- `reflection_choice` → "我明白了：{reflection_choice对应的反思}"（如果选了"我还不确定"则不写这条）
- 思维点（按主题）→ "我体会到了：{该主题的核心思维}"

## 四、超能力星（按主题，C2 一并实现）

| 主题 | 超能力星 | 核心思维 |
|---|---|---|
| neliao 积水侦探 | 💡 数据思维 | 数据质量决定预测 |
| guoyuan 果园防虫 | 🔍 辨别思维 | 不能只看表面，要综合判断 |
| shiwu 失物招领 | 🤝 协作思维 | AI出方案，人做决策 |
| mao 流浪猫领养 | ❤️ 同理心 | AI整理信息，人负责温度 |

只有"成功完成（⭐或✅）"才点亮超能力星；🌱成长中给"参与徽章"但不点亮星（鼓励孩子再来一次点亮它）。

## 五、最小反思交互的选项与回应

失败后果后给孩子 4 个选项：
1. "线索不够/不全" → 橙橙："对！给AI的线索越全，它越准。"
2. "混进了没用的线索" → 橙橙："没错！没用的线索会把AI带偏。"
3. "我不该直接相信它的结果" → 橙橙："哇，这个领悟最重要——AI说的不一定对，要靠你判断。"
4. "我还不确定" → 橙橙："没关系！我们再玩一次，你就会发现了。"

每个选项都要正向回应，尤其第4个绝不让孩子觉得选错。

---

*这是 Phase C2 的产品定义，供 @miso 实现 journey 状态机、通关判定、报告生成、反思交互时遵循。*
