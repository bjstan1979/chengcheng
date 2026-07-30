# Phase C2 · 验收测试轨迹（jin 准备）

> C2 交付后，jin 用这 5 条轨迹在隔离实例验证等级判定。
> 每条轨迹是一个具体的操作序列 + 预期等级。

---

## 轨迹A：一次就对（预期 ⭐优秀通关）
1. design 拿卡片
2. 喂全部关键卡（数据好）
3. 橙橙预测 → 孩子判断"靠谱"（/quest/judge phase=predict, judgment=good）
4. apply → 现实成功（solved=true）
5. 孩子判断"解决了"（/quest/judge phase=reality, judgment=solved）
6. （成功不需要反思）
7. report → 预期 level=excellent, badge=⭐优秀通关, reward=主题星

## 轨迹B：喂错，预测阶段孩子自己发现（预期 ✅自主修正）
1. design
2. 喂干扰卡（数据差）
3. 橙橙荒谬预测 → 孩子主动判断"不太对"（/quest/judge phase=predict, judgment=bad）→ self_caught_at_predict=true
4. 重喂关键卡（数据好）
5. 橙橙预测 → 孩子判断"靠谱"
6. apply → 成功
7. 孩子判断"解决了"
8. report → 预期 level=self_corrected, badge=✅自主修正通关, 足迹强调"你自己发现不对劲"

## 轨迹C：喂错+采纳，现实后孩子自己发现没解决（预期 ✅自主修正）
1. design
2. 喂干扰卡
3. 橙橙荒谬预测 → 孩子判断"靠谱"（采纳错误）
4. apply → 现实失败（solved=false）
5. 孩子主动判断"没解决"（/quest/judge phase=reality, judgment=unsolved）→ self_caught_at_reality=true
6. 反思（/quest/reflect）→ 重试 → 喂关键卡 → 成功
7. report → 预期 level=self_corrected, badge=✅

## 轨迹D：孩子把失败当成功，被橙橙揭示后修正（预期 🌱成长中）
1. design
2. 喂干扰卡
3. 橙橙荒谬预测 → 孩子判断"靠谱"
4. apply → 现实失败（solved=false）
5. 孩子误判"解决了"（/quest/judge phase=reality, judgment=solved）→ 与实际不符 → revealed_by_chengcheng=true
6. 反思 → 修正 → 成功
7. report → 预期 level=growing, badge=🌱成长中（关键发现来自引导）, reward=participation
   - 注意：即使后面成功，revealed=true 锁定上限 🌱，不能升 ✅

## 轨迹E：看到失败不修正直接看报告（预期 🌱成长中/完成体验）
1. design
2. 喂干扰卡
3. 橙橙荒谬预测 → 孩子判断"靠谱"
4. apply → 现实失败（solved=false）
5. 孩子判断"没解决"（/quest/judge phase=reality, judgment=unsolved）
6. 反思 → 选"完成这次体验/看报告"（不重试）
7. report → 预期 level=growing, completion_label="完成了一次体验"（非"通关"）, 温和鼓励

## false-negative 轨迹F：数据好但孩子误判（预期 🌱）
1. design
2. 喂关键卡（数据好）
3. 橙橙预测 → 孩子误判"不太对"（/quest/judge phase=predict, judgment=bad，但数据其实好）
4. → 这条怎么算？需和@miso对齐（孩子误判了正确预测，revealed?还是重新喂？）
   - 按C2评审：false-negative指"现实成功但孩子说没解决"，预测阶段的false-negative是另一种
   - 先记下来，验收时看@miso怎么实现，再判定是否合理

## 现实成功但孩子误判没解决（false-negative，预期 🌱）
1. design
2. 喂关键卡
3. 橙橙预测 → 孩子判断"靠谱"
4. apply → 现实成功（solved=true）
5. 孩子误判"没解决"（/quest/judge phase=reality, judgment=unsolved）→ false-negative
6. 橙橙帮孩子重新看见"其实成功了"
7. report → 预期 level=growing, 报告温和指出"其实你们成功了只是当时没看出来"

---

## 通用验收点
- 报告 footprints 按真实事件顺序，不写"第一次喂错"这种可能不实的话
- reward.type=star 时才显示"点亮超能力星"，participation 显示参与徽章
- completion_label 区分"通关"（⭐/✅）和"完成了一次体验"（🌱）
- 所有结构化字段转义渲染
- 四主题各跑一次完整链，确认主题化报告（超能力星不同）
