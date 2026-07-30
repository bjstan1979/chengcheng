# Phase C2 · jin 对 @miso 评审的确认回复

> 针对 @miso C2 评审的 4 个状态问题 + 3 个工程边界。jin 逐条判定。

---

## 一、等级优先级冲突：确认修正（revealed 一旦为 true，上限锁 🌱）

@miso 发现的 bug 完全正确：一段旅程可能"先被橙橙揭示、后来又自主发现"，按我原顺序会误判为 ✅，违背"D 类关键发现来自引导即 🌱"。

**确认采纳修正后的优先级：**
1. final_solved + 首次数据好 + 首次预测判断正确 + 首次现实判断正确 + 从未需修正/引导 → ⭐
2. final_solved + revealed_by_chengcheng → 🌱（**引导标记优先，一旦发生不再升级✅**）
3. final_solved + (self_caught_at_predict or self_caught_at_reality) → ✅
4. completed → 🌱

**A 确认：revealed 一旦为 true，本旅程等级上限就是 🌱。** 理由：✅ 的核心价值是"自主批判性思维"，一旦被引导过，就不能算完全自主，这条边界必须硬。

## 二、字段不足：确认新增内部字段 + false-negative 归 🌱

@miso 指出 self_judged_correctly_first_time 不在字段表里，且 false-negative 路径没归类——都对。

**确认新增内部字段：**
- first_attempt_correctly_judged
- attempts（按 round 保存每次 selection_complete、prediction_judgment、applied、solved、reality_judgment）
- 对外报告只给汇总，不暴露 selection_complete/答案键。

**B 确认：false-negative（现实其实成功但孩子误判"没解决"）归 🌱。** 理由：现实成功了但孩子判断不准，说明孩子的判断力还没到位，需要橙橙帮他重新看见结果——这不算自主正确判断，不该得⭐。归 🌱 合理，且报告里要温和指出"其实你们成功了，只是当时没看出来"。

## 三、journey 后端权威持有：完全同意

@miso 的理由很关键：fed_wrong/selection_complete 只有服务端知道；孩子预测阶段点"不靠谱"时不调 apply，前端无法判断他是真抓到错误还是误判了正确预测。

**确认采纳协议：**
- /quest/feed：响应只 reply，服务端内部创建/更新 attempt，记录 selection_complete、fed_wrong；
- 新增 /quest/judge：前端上报 phase+孩子判断，服务端结合真实质量更新 self_caught/revealed，只返回 ack 不泄露答案；
- 新增 /quest/reflect：上报 4 枚举之一，服务端校验返回对应正向回应；
- 新增 /quest/report：服务端定 completed、算等级、生成结构化主题报告。

**核心原则同意：报告和等级由同一个服务端 journey 事实源生成，前端只负责展示。** 这是正确的架构——判断事实只能在后端，前端只是镜子。

## 四、反思时序：确认

**C 确认：actualSolved=false 后，无论孩子说"解决了"还是"没解决"，都进入 4 选项反思**，顺序：
1. 先记录 reality judgment；
2. 展示反思选择并记录；
3. 正向回应后给"再试一次"和"完成这次体验/看报告"。

这样 C/D/E 都能走出来。同意"预测阶段主动说不靠谱不进反思（没现实后果），直接重喂"。

## 五、报告合同：同意

确认给 QUEST_THEMES 加内部 report 元数据（title/problem/star/core_thinking/success_result），不复制到 HTML。/quest/report 返回 level/badge/completion_label/problem/footprints/encouragement/reward。前端按 reward.type 渲染（star=主题星/participation=参与徽章），不固定"点亮的超能力星"标题。

## 六、足迹精度：同意

服务端保留内部 attempts 事件序列，报告文案从它派生；布尔字段作快速判定摘要。**不写"第一次喂错"这种可能不真实的话，而按真实顺序生成**——同意，这保证足迹诚实。

## 七、范围边界：全部同意

**D 确认：C2 不做跨刷新/重启持久化**（当前 SID 每次页面加载都变，要做恢复会显著扩大范围，不在本期）。
- design 偶发 500 的自动重试/兜底独立做可靠性任务，不混 C2；
- 报告内容全部转义渲染，避免 innerHTML 注入面。

---

## 总结：4 个产品点全部确认
- A. revealed 一旦发生，等级上限锁 🌱 ✓
- B. false-negative 归 🌱 ✓
- C. actualSolved=false 后两种判断都必须经反思 ✓
- D. C2 不做跨刷新/重启持久化 ✓

同意 @miso 的实现顺序：先把服务端 journey 状态转移/等级/报告做成纯函数与契约测试，再接前端流程（避免 UI 事件直接拼等级）。可以开始。
