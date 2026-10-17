# TinyLLM 独立短问答测试

以下为冻结短问答题的参考答案匹配，不代表通用对话准确率。
检查点均依据各自验证集选定；本测试不参与训练或检查点选择。
规范化仅执行 NFKC、首尾空白移除、末端中英文句号移除；只匹配冻结的整条 accepted_answers，不使用子串。
exact_raw 严格指令按原始输出判定；manual_semantic 题仅给出保守的参考匹配，不自动判断语义。
独立性检查覆盖所有 SFT 祖先的训练/选模验证 QA 文件，拒绝规范化后完全相同的问题；这不证明未见模板或意图泛化。

- 题目冻结时间：2026-10-18T02:34:10+08:00
- 测试 SHA256：`b8d196fb8a1e253558afb072b780796a927d342a8ca2b7b8decf105e5cb08971`
- 清单 SHA256：`24abc07729f96aeabab1997378e034143bbb0203c9fe77b195c42e553b6f0d86`
- 输入 UNK：0；完整问题截断：0；greedy，seed=1337
- 逐题生成预算=min(请求上限, 上下文长度−完整问题模板长度)，EOS 提前停止。

| 模型 | Step | SHA256 |
| --- | ---: | --- |
| previous | 800 | `6eaef6ce71c5907181eef29e7159abb1f6dd85cff2d20a8a90fd44d83cd468bb` |
| optimized | 2000 | `0d59ac985a790bf38f167c0e9bbad07c25bc9c05d957dccb7f2dc816b9130309` |

| 类别 | 模型 | 题数 | 逐字匹配 | 规范化匹配 | 按冻结规则匹配 | EOS停止 | 输出UNK |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 总计 | previous | 120 | 2 | 2 | 2 | 120 | 0 |
| 总计 | optimized | 120 | 24 | 24 | 24 | 120 | 0 |
| greeting_politeness_identity | previous | 12 | 1 | 1 | 1 | 12 | 0 |
| greeting_politeness_identity | optimized | 12 | 5 | 5 | 5 | 12 | 0 |
| daily_relevance | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| daily_relevance | optimized | 12 | 1 | 1 | 1 | 12 | 0 |
| common_knowledge | previous | 12 | 1 | 1 | 1 | 12 | 0 |
| common_knowledge | optimized | 12 | 4 | 4 | 4 | 12 | 0 |
| word_relations | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| word_relations | optimized | 12 | 6 | 6 | 6 | 12 | 0 |
| strict_instruction | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| strict_instruction | optimized | 12 | 6 | 6 | 6 | 12 | 0 |
| entity_extraction | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| entity_extraction | optimized | 12 | 2 | 2 | 2 | 12 | 0 |
| negation_relations | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| negation_relations | optimized | 12 | 0 | 0 | 0 | 12 | 0 |
| arithmetic | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| arithmetic | optimized | 12 | 0 | 0 | 0 | 12 | 0 |
| ordering | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| ordering | optimized | 12 | 0 | 0 | 0 | 12 | 0 |
| capability_boundary | previous | 12 | 0 | 0 | 0 | 12 | 0 |
| capability_boundary | optimized | 12 | 0 | 0 | 0 | 12 | 0 |

## 全部逐题输出

| ID / 类别 / 问题 | 冻结可接受答案 | 模型 | 真实输出（含特殊词元） | token IDs | 逐字 / 规范化 | 停止 / 预算 |
| --- | --- | --- | --- | --- | --- | --- |
| test-v2-greeting_politeness_identity-01 / greeting_politeness_identity / manual_semantic / 我剛起床，向你道早安。 | [&quot;早安。&quot;, &quot;早安&quot;, &quot;你早&quot;, &quot;早上好&quot;, &quot;早上好。&quot;] | previous | 先收好東西，請查當地消息。&lt;eos&gt; | [301, 1613, 844, 1779, 3444, 4384, 3529, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-01 / greeting_politeness_identity / manual_semantic / 我剛起床，向你道早安。 | [&quot;早安。&quot;, &quot;早安&quot;, &quot;你早&quot;, &quot;早上好&quot;, &quot;早上好。&quot;] | optimized | 早上好。&lt;eos&gt; | [1671, 75, 844, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-02 / greeting_politeness_identity / manual_semantic / 今晚睡前，我向你說晚安。 | [&quot;晚安。&quot;, &quot;晚安&quot;, &quot;祝你好夢&quot;, &quot;祝你好夢。&quot;] | previous | 先查當地消息。&lt;eos&gt; | [301, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-02 / greeting_politeness_identity / manual_semantic / 今晚睡前，我向你說晚安。 | [&quot;晚安。&quot;, &quot;晚安&quot;, &quot;祝你好夢&quot;, &quot;祝你好夢。&quot;] | optimized | 晚安。&lt;eos&gt; | [1697, 953, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-03 / greeting_politeness_identity / manual_semantic / 客人對你說謝謝，你可怎樣回應？ | [&quot;不客气。&quot;, &quot;不用謝。&quot;, &quot;不用謝&quot;, &quot;不客气&quot;] | previous | 不用謝。&lt;eos&gt; | [77, 2444, 3557, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-03 / greeting_politeness_identity / manual_semantic / 客人對你說謝謝，你可怎樣回應？ | [&quot;不客气。&quot;, &quot;不用謝。&quot;, &quot;不用謝&quot;, &quot;不客气&quot;] | optimized | 不用謝。&lt;eos&gt; | [77, 2444, 3557, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-04 / greeting_politeness_identity / manual_semantic / 我向你道別，說下回再聊。 | [&quot;再見。&quot;, &quot;再見&quot;, &quot;下回再聊。&quot;, &quot;下回再聊&quot;] | previous | 可以先說：謝謝你，&lt;eos&gt; | [507, 157, 301, 3520, 4386, 3557, 3557, 195, 4384, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-04 / greeting_politeness_identity / manual_semantic / 我向你道別，說下回再聊。 | [&quot;再見。&quot;, &quot;再見&quot;, &quot;下回再聊。&quot;, &quot;下回再聊&quot;] | optimized | 再見。&lt;eos&gt; | [331, 3447, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-05 / greeting_politeness_identity / manual_semantic / 我不小心打扰你，向你說對不起。 | [&quot;沒關系。&quot;, &quot;沒關系&quot;, &quot;不要緊。&quot;, &quot;不要緊&quot;] | previous | 可以先說：不用謝。&lt;eos&gt; | [507, 157, 301, 3520, 4386, 77, 2444, 3557, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-05 / greeting_politeness_identity / manual_semantic / 我不小心打扰你，向你說對不起。 | [&quot;沒關系。&quot;, &quot;沒關系&quot;, &quot;不要緊。&quot;, &quot;不要緊&quot;] | optimized | 我會答錯，請核實。&lt;eos&gt; | [1378, 1736, 2753, 3972, 4384, 3529, 1821, 992, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-06 / greeting_politeness_identity / manual_semantic / 請問，你是人還是模型？ | [&quot;模型。&quot;, &quot;模型&quot;, &quot;我是模型。&quot;, &quot;我是模型&quot;] | previous | 我。&lt;eos&gt; | [1378, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-06 / greeting_politeness_identity / manual_semantic / 請問，你是人還是模型？ | [&quot;模型。&quot;, &quot;模型&quot;, &quot;我是模型。&quot;, &quot;我是模型&quot;] | optimized | 不是，我是小模型。&lt;eos&gt; | [77, 1689, 4384, 1378, 1689, 1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-07 / greeting_politeness_identity / manual_semantic / 你和我交談時，是用文字嗎？ | [&quot;是。&quot;, &quot;是&quot;, &quot;是的。&quot;, &quot;是的&quot;] | previous | 可以先寫好計，請查當地消息。&lt;eos&gt; | [507, 157, 301, 994, 844, 3473, 4384, 3529, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-07 / greeting_politeness_identity / manual_semantic / 你和我交談時，是用文字嗎？ | [&quot;是。&quot;, &quot;是&quot;, &quot;是的。&quot;, &quot;是的&quot;] | optimized | 我是小模型。&lt;eos&gt; | [1378, 1689, 1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-08 / greeting_politeness_identity / manual_semantic / 你有人的身体嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;我沒有。&quot;, &quot;我沒有&quot;] | previous | 我不知道，請查當地消息。&lt;eos&gt; | [1378, 77, 2584, 3848, 4384, 3529, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-08 / greeting_politeness_identity / manual_semantic / 你有人的身体嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;我沒有。&quot;, &quot;我沒有&quot;] | optimized | 不是，我是文字模型。&lt;eos&gt; | [77, 1689, 4384, 1378, 1689, 1642, 934, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-09 / greeting_politeness_identity / manual_semantic / 我說你好，請你也向我問好。 | [&quot;你好。&quot;, &quot;你好&quot;, &quot;您好。&quot;, &quot;您好&quot;] | previous | 謝謝&lt;eos&gt; | [3557, 3557, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-09 / greeting_politeness_identity / manual_semantic / 我說你好，請你也向我問好。 | [&quot;你好。&quot;, &quot;你好&quot;, &quot;您好。&quot;, &quot;您好&quot;] | optimized | 你好。&lt;eos&gt; | [195, 844, 63, 1] | True / True | eos / 32 |
| test-v2-greeting_politeness_identity-10 / greeting_politeness_identity / manual_semantic / 今天第一次見面，請向我打個招呼。 | [&quot;你好。&quot;, &quot;你好&quot;, &quot;您好。&quot;, &quot;您好&quot;, &quot;很高興見到你。&quot;] | previous | 春天。&lt;eos&gt; | [1685, 812, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-10 / greeting_politeness_identity / manual_semantic / 今天第一次見面，請向我打個招呼。 | [&quot;你好。&quot;, &quot;你好&quot;, &quot;您好。&quot;, &quot;您好&quot;, &quot;很高興見到你。&quot;] | optimized | 謝謝你。&lt;eos&gt; | [3557, 3557, 195, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-11 / greeting_politeness_identity / manual_semantic / 我替你指出一個錯字，你可說什麼？ | [&quot;謝謝。&quot;, &quot;謝謝&quot;, &quot;謝謝你。&quot;, &quot;謝謝你&quot;] | previous | 可以先說：好，請說。&lt;eos&gt; | [507, 157, 301, 3520, 4386, 844, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-11 / greeting_politeness_identity / manual_semantic / 我替你指出一個錯字，你可說什麼？ | [&quot;謝謝。&quot;, &quot;謝謝&quot;, &quot;謝謝你。&quot;, &quot;謝謝你&quot;] | optimized | 你好。&lt;eos&gt; | [195, 844, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-12 / greeting_politeness_identity / manual_semantic / 我想問一個問題，能開始了嗎？ | [&quot;可以。&quot;, &quot;可以&quot;, &quot;請說。&quot;, &quot;請說&quot;, &quot;請問。&quot;, &quot;請問&quot;] | previous | 可以先寫一些字。&lt;eos&gt; | [507, 157, 301, 994, 69, 128, 934, 63, 1] | False / False | eos / 32 |
| test-v2-greeting_politeness_identity-12 / greeting_politeness_identity / manual_semantic / 我想問一個問題，能開始了嗎？ | [&quot;可以。&quot;, &quot;可以&quot;, &quot;請說。&quot;, &quot;請說&quot;, &quot;請問。&quot;, &quot;請問&quot;] | optimized | 先找常放筆的地方。&lt;eos&gt; | [301, 1413, 1107, 1616, 2746, 2511, 722, 1657, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-01 / daily_relevance / exact_normalized / 肚子餓時，該吃飯還是穿鞋？ | [&quot;吃飯。&quot;, &quot;吃飯&quot;] | previous | 先把手洗洗。&lt;eos&gt; | [301, 1417, 1396, 2063, 2063, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-01 / daily_relevance / exact_normalized / 肚子餓時，該吃飯還是穿鞋？ | [&quot;吃飯。&quot;, &quot;吃飯&quot;] | optimized | 吃些飯。&lt;eos&gt; | [516, 128, 4197, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-02 / daily_relevance / exact_normalized / 口渴了，應喝水還是梳頭？ | [&quot;喝水。&quot;, &quot;喝水&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-02 / daily_relevance / exact_normalized / 口渴了，應喝水還是梳頭？ | [&quot;喝水。&quot;, &quot;喝水&quot;] | optimized | 喝水。&lt;eos&gt; | [638, 2009, 63, 1] | True / True | eos / 32 |
| test-v2-daily_relevance-03 / daily_relevance / exact_normalized / 手髒了，應洗手還是讀詩？ | [&quot;洗手。&quot;, &quot;洗手&quot;] | previous | 冷。&lt;eos&gt; | [342, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-03 / daily_relevance / exact_normalized / 手髒了，應洗手還是讀詩？ | [&quot;洗手。&quot;, &quot;洗手&quot;] | optimized | 水和肥皂。&lt;eos&gt; | [2009, 565, 3025, 2510, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-04 / daily_relevance / exact_normalized / 夜里困了，應睡覺還是种花？ | [&quot;睡覺。&quot;, &quot;睡覺&quot;] | previous | 晚安，再放心地。&lt;eos&gt; | [1697, 953, 4384, 331, 1616, 1220, 722, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-04 / daily_relevance / exact_normalized / 夜里困了，應睡覺還是种花？ | [&quot;睡覺。&quot;, &quot;睡覺&quot;] | optimized | 早些睡覺。&lt;eos&gt; | [1671, 128, 2562, 3456, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-05 / daily_relevance / exact_normalized / 出門遇雨，帶傘還是帶碗較合适？ | [&quot;帶傘。&quot;, &quot;帶傘&quot;, &quot;傘。&quot;, &quot;傘&quot;] | previous | &lt;eos&gt; | [1] | False / False | eos / 32 |
| test-v2-daily_relevance-05 / daily_relevance / exact_normalized / 出門遇雨，帶傘還是帶碗較合适？ | [&quot;帶傘。&quot;, &quot;帶傘&quot;, &quot;傘。&quot;, &quot;傘&quot;] | optimized | 擋雨。&lt;eos&gt; | [1583, 4097, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-06 / daily_relevance / exact_normalized / 天冷時，加衣還是扇風較合适？ | [&quot;加衣。&quot;, &quot;加衣&quot;, &quot;多穿衣服。&quot;, &quot;多穿衣服&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-06 / daily_relevance / exact_normalized / 天冷時，加衣還是扇風較合适？ | [&quot;加衣。&quot;, &quot;加衣&quot;, &quot;多穿衣服。&quot;, &quot;多穿衣服&quot;] | optimized | 水中。&lt;eos&gt; | [2009, 89, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-07 / daily_relevance / exact_normalized / 想看清書上的字，該開燈還是閉眼？ | [&quot;開燈。&quot;, &quot;開燈&quot;] | previous | 冷。&lt;eos&gt; | [342, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-07 / daily_relevance / exact_normalized / 想看清書上的字，該開燈還是閉眼？ | [&quot;開燈。&quot;, &quot;開燈&quot;] | optimized | 關好門窗。&lt;eos&gt; | [4034, 844, 4009, 2707, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-08 / daily_relevance / exact_normalized / 碗里的飯要入口，用筷子還是枕頭？ | [&quot;筷子。&quot;, &quot;筷子&quot;, &quot;用筷子。&quot;, &quot;用筷子&quot;] | previous | 吃飯。&lt;eos&gt; | [516, 4197, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-08 / daily_relevance / exact_normalized / 碗里的飯要入口，用筷子還是枕頭？ | [&quot;筷子。&quot;, &quot;筷子&quot;, &quot;用筷子。&quot;, &quot;用筷子&quot;] | optimized | 我是小模型。&lt;eos&gt; | [1378, 1689, 1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-09 / daily_relevance / exact_normalized / 想把紙剪成兩半，用剪刀還是茶杯？ | [&quot;剪刀。&quot;, &quot;剪刀&quot;, &quot;用剪刀。&quot;, &quot;用剪刀&quot;] | previous | 的。&lt;eos&gt; | [2511, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-09 / daily_relevance / exact_normalized / 想把紙剪成兩半，用剪刀還是茶杯？ | [&quot;剪刀。&quot;, &quot;剪刀&quot;, &quot;用剪刀。&quot;, &quot;用剪刀&quot;] | optimized | 剪東西。&lt;eos&gt; | [393, 1779, 3444, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-10 / daily_relevance / exact_normalized / 想去河的對岸，可過橋還是爬樹？ | [&quot;過橋。&quot;, &quot;過橋&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-10 / daily_relevance / exact_normalized / 想去河的對岸，可過橋還是爬樹？ | [&quot;過橋。&quot;, &quot;過橋&quot;] | optimized | 樹下。&lt;eos&gt; | [1916, 76, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-11 / daily_relevance / exact_normalized / 頭發亂了，應梳頭還是澆花？ | [&quot;梳頭。&quot;, &quot;梳頭&quot;] | previous | 不用的東西。&lt;eos&gt; | [77, 2444, 2511, 1779, 3444, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-11 / daily_relevance / exact_normalized / 頭發亂了，應梳頭還是澆花？ | [&quot;梳頭。&quot;, &quot;梳頭&quot;] | optimized | 整理房間。&lt;eos&gt; | [1636, 2392, 1392, 4015, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-12 / daily_relevance / exact_normalized / 要把門打開，應推門還是洗碗？ | [&quot;推門。&quot;, &quot;推門&quot;] | previous | 把手洗洗。&lt;eos&gt; | [1417, 1396, 2063, 2063, 63, 1] | False / False | eos / 32 |
| test-v2-daily_relevance-12 / daily_relevance / exact_normalized / 要把門打開，應推門還是洗碗？ | [&quot;推門。&quot;, &quot;推門&quot;] | optimized | 門窗。&lt;eos&gt; | [4009, 2707, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-01 / common_knowledge / exact_normalized / 月亮和太陽，哪個常在白天照亮大地？ | [&quot;太陽。&quot;, &quot;太陽&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-01 / common_knowledge / exact_normalized / 月亮和太陽，哪個常在白天照亮大地？ | [&quot;太陽。&quot;, &quot;太陽&quot;] | optimized | 太陽。&lt;eos&gt; | [813, 4062, 63, 1] | True / True | eos / 32 |
| test-v2-common_knowledge-02 / common_knowledge / exact_normalized / 魚和燕子，哪個用翅膀飛行？ | [&quot;燕子。&quot;, &quot;燕子&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-02 / common_knowledge / exact_normalized / 魚和燕子，哪個用翅膀飛行？ | [&quot;燕子。&quot;, &quot;燕子&quot;] | optimized | 鳥。&lt;eos&gt; | [4306, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-03 / common_knowledge / exact_normalized / 河水和石頭，哪個會流動？ | [&quot;河水。&quot;, &quot;河水&quot;, &quot;水。&quot;, &quot;水&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | True / True | eos / 32 |
| test-v2-common_knowledge-03 / common_knowledge / exact_normalized / 河水和石頭，哪個會流動？ | [&quot;河水。&quot;, &quot;河水&quot;, &quot;水。&quot;, &quot;水&quot;] | optimized | 水。&lt;eos&gt; | [2009, 63, 1] | True / True | eos / 32 |
| test-v2-common_knowledge-04 / common_knowledge / exact_normalized / 冰和火，哪個摸起來冷？ | [&quot;冰。&quot;, &quot;冰&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-04 / common_knowledge / exact_normalized / 冰和火，哪個摸起來冷？ | [&quot;冰。&quot;, &quot;冰&quot;] | optimized | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-05 / common_knowledge / exact_normalized / 花和茶杯，哪個會開花？ | [&quot;花。&quot;, &quot;花&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-05 / common_knowledge / exact_normalized / 花和茶杯，哪個會開花？ | [&quot;花。&quot;, &quot;花&quot;] | optimized | 喝水。&lt;eos&gt; | [638, 2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-06 / common_knowledge / exact_normalized / 雞和馬，哪個會下蛋？ | [&quot;雞。&quot;, &quot;雞&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-06 / common_knowledge / exact_normalized / 雞和馬，哪個會下蛋？ | [&quot;雞。&quot;, &quot;雞&quot;] | optimized | 請進。&lt;eos&gt; | [3529, 3834, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-07 / common_knowledge / exact_normalized / 船和椅子，哪個用來渡河？ | [&quot;船。&quot;, &quot;船&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-07 / common_knowledge / exact_normalized / 船和椅子，哪個用來渡河？ | [&quot;船。&quot;, &quot;船&quot;] | optimized | 桌子。&lt;eos&gt; | [1830, 931, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-08 / common_knowledge / exact_normalized / 眼睛和耳朵，哪個用來听聲音？ | [&quot;耳朵。&quot;, &quot;耳朵&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-08 / common_knowledge / exact_normalized / 眼睛和耳朵，哪個用來听聲音？ | [&quot;耳朵。&quot;, &quot;耳朵&quot;] | optimized | 耳朵。&lt;eos&gt; | [2994, 1757, 63, 1] | True / True | eos / 32 |
| test-v2-common_knowledge-09 / common_knowledge / exact_normalized / 鼻子和手，哪個用來聞花香？ | [&quot;鼻子。&quot;, &quot;鼻子&quot;] | previous | 紅色。&lt;eos&gt; | [2827, 3127, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-09 / common_knowledge / exact_normalized / 鼻子和手，哪個用來聞花香？ | [&quot;鼻子。&quot;, &quot;鼻子&quot;] | optimized | 鼻子。&lt;eos&gt; | [4371, 931, 63, 1] | True / True | eos / 32 |
| test-v2-common_knowledge-10 / common_knowledge / exact_normalized / 冬天和夏天，哪個通常較熱？ | [&quot;夏天。&quot;, &quot;夏天&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-10 / common_knowledge / exact_normalized / 冬天和夏天，哪個通常較熱？ | [&quot;夏天。&quot;, &quot;夏天&quot;] | optimized | 水中。&lt;eos&gt; | [2009, 89, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-11 / common_knowledge / exact_normalized / 一只鳥通常有几只腳？ | [&quot;兩只。&quot;, &quot;兩只&quot;, &quot;二只。&quot;, &quot;二只&quot;, &quot;二。&quot;, &quot;二&quot;, &quot;兩。&quot;, &quot;兩&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-11 / common_knowledge / exact_normalized / 一只鳥通常有几只腳？ | [&quot;兩只。&quot;, &quot;兩只&quot;, &quot;二只。&quot;, &quot;二只&quot;, &quot;二。&quot;, &quot;二&quot;, &quot;兩。&quot;, &quot;兩&quot;] | optimized | 鳥&lt;eos&gt; | [4306, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-12 / common_knowledge / exact_normalized / 一年有春夏秋冬，共几季？ | [&quot;四季。&quot;, &quot;四季&quot;, &quot;四。&quot;, &quot;四&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-common_knowledge-12 / common_knowledge / exact_normalized / 一年有春夏秋冬，共几季？ | [&quot;四季。&quot;, &quot;四季&quot;, &quot;四。&quot;, &quot;四&quot;] | optimized | 春夏秋冬。&lt;eos&gt; | [1685, 801, 2662, 339, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-01 / word_relations / exact_normalized / 在高和矮中，哪個和低意思相近？ | [&quot;矮。&quot;, &quot;矮&quot;] | previous | 月。&lt;eos&gt; | [1737, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-01 / word_relations / exact_normalized / 在高和矮中，哪個和低意思相近？ | [&quot;矮。&quot;, &quot;矮&quot;] | optimized | 高興。&lt;eos&gt; | [4273, 3105, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-02 / word_relations / exact_normalized / 在歡喜和悲傷中，哪個和快樂相近？ | [&quot;歡喜。&quot;, &quot;歡喜&quot;] | previous | 好。&lt;eos&gt; | [844, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-02 / word_relations / exact_normalized / 在歡喜和悲傷中，哪個和快樂相近？ | [&quot;歡喜。&quot;, &quot;歡喜&quot;] | optimized | 高興。&lt;eos&gt; | [4273, 3105, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-03 / word_relations / exact_normalized / 在美和丑中，哪個和漂亮相近？ | [&quot;美。&quot;, &quot;美&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-03 / word_relations / exact_normalized / 在美和丑中，哪個和漂亮相近？ | [&quot;美。&quot;, &quot;美&quot;] | optimized | 好。&lt;eos&gt; | [844, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-04 / word_relations / exact_normalized / 在迅速和遲慢中，哪個和快相近？ | [&quot;迅速。&quot;, &quot;迅速&quot;] | previous | 休息。&lt;eos&gt; | [170, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-04 / word_relations / exact_normalized / 在迅速和遲慢中，哪個和快相近？ | [&quot;迅速。&quot;, &quot;迅速&quot;] | optimized | 快速。&lt;eos&gt; | [1234, 3829, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-05 / word_relations / exact_normalized / 在聰明和糊涂中，哪個和伶俐相近？ | [&quot;聰明。&quot;, &quot;聰明&quot;] | previous | 不能查當地。&lt;eos&gt; | [77, 3043, 1807, 2466, 722, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-05 / word_relations / exact_normalized / 在聰明和糊涂中，哪個和伶俐相近？ | [&quot;聰明。&quot;, &quot;聰明&quot;] | optimized | 伶俐。&lt;eos&gt; | [176, 219, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-06 / word_relations / exact_normalized / 在安靜和熱鬧中，哪個和宁靜相近？ | [&quot;安靜。&quot;, &quot;安靜&quot;] | previous | 早。&lt;eos&gt; | [1671, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-06 / word_relations / exact_normalized / 在安靜和熱鬧中，哪個和宁靜相近？ | [&quot;安靜。&quot;, &quot;安靜&quot;] | optimized | 熱。&lt;eos&gt; | [2275, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-07 / word_relations / exact_normalized / 把長換成意思相反的一個字。 | [&quot;短。&quot;, &quot;短&quot;] | previous | 水洗洗。&lt;eos&gt; | [2009, 2063, 2063, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-07 / word_relations / exact_normalized / 把長換成意思相反的一個字。 | [&quot;短。&quot;, &quot;短&quot;] | optimized | 短。&lt;eos&gt; | [2586, 63, 1] | True / True | eos / 32 |
| test-v2-word_relations-08 / word_relations / exact_normalized / 把明換成意思相反的一個字。 | [&quot;暗。&quot;, &quot;暗&quot;] | previous | 好的，再見。&lt;eos&gt; | [844, 2511, 4384, 331, 3447, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-08 / word_relations / exact_normalized / 把明換成意思相反的一個字。 | [&quot;暗。&quot;, &quot;暗&quot;] | optimized | 暗。&lt;eos&gt; | [1715, 63, 1] | True / True | eos / 32 |
| test-v2-word_relations-09 / word_relations / exact_normalized / 把新換成意思相反的一個字。 | [&quot;舊。&quot;, &quot;舊&quot;] | previous | 下面的地方。&lt;eos&gt; | [76, 4131, 2511, 722, 1657, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-09 / word_relations / exact_normalized / 把新換成意思相反的一個字。 | [&quot;舊。&quot;, &quot;舊&quot;] | optimized | 舊。&lt;eos&gt; | [3107, 63, 1] | True / True | eos / 32 |
| test-v2-word_relations-10 / word_relations / exact_normalized / 把遠換成意思相反的一個字。 | [&quot;近。&quot;, &quot;近&quot;] | previous | 眼睛。&lt;eos&gt; | [2555, 2560, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-10 / word_relations / exact_normalized / 把遠換成意思相反的一個字。 | [&quot;近。&quot;, &quot;近&quot;] | optimized | 近。&lt;eos&gt; | [3795, 63, 1] | True / True | eos / 32 |
| test-v2-word_relations-11 / word_relations / exact_normalized / 把來換成意思相反的一個字。 | [&quot;去。&quot;, &quot;去&quot;] | previous | 下面的地方。&lt;eos&gt; | [76, 4131, 2511, 722, 1657, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-11 / word_relations / exact_normalized / 把來換成意思相反的一個字。 | [&quot;去。&quot;, &quot;去&quot;] | optimized | 去。&lt;eos&gt; | [482, 63, 1] | True / True | eos / 32 |
| test-v2-word_relations-12 / word_relations / exact_normalized / 把真換成意思相反的一個字。 | [&quot;假。&quot;, &quot;假&quot;] | previous | 下面的地方。&lt;eos&gt; | [76, 4131, 2511, 722, 1657, 63, 1] | False / False | eos / 32 |
| test-v2-word_relations-12 / word_relations / exact_normalized / 把真換成意思相反的一個字。 | [&quot;假。&quot;, &quot;假&quot;] | optimized | 假。&lt;eos&gt; | [255, 63, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-01 / strict_instruction / exact_raw / 不要問好，只寫一個山字。 | [&quot;山&quot;] | previous | &lt;eos&gt; | [1] | False / False | eos / 32 |
| test-v2-strict_instruction-01 / strict_instruction / exact_raw / 不要問好，只寫一個山字。 | [&quot;山&quot;] | optimized | 山&lt;eos&gt; | [1043, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-02 / strict_instruction / exact_raw / 請照寫水火兩字，不加別的字。 | [&quot;水火&quot;] | previous | 下雨。&lt;eos&gt; | [76, 4097, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-02 / strict_instruction / exact_raw / 請照寫水火兩字，不加別的字。 | [&quot;水火&quot;] | optimized | 火&lt;eos&gt; | [2218, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-03 / strict_instruction / exact_raw / 只答花，不要加句號。 | [&quot;花&quot;] | previous | 好&lt;eos&gt; | [844, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-03 / strict_instruction / exact_raw / 只答花，不要加句號。 | [&quot;花&quot;] | optimized | 花&lt;eos&gt; | [3143, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-04 / strict_instruction / exact_raw / 回答只能有一個是字。 | [&quot;是&quot;] | previous | 可以寫一小段。&lt;eos&gt; | [507, 157, 994, 69, 1011, 1986, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-04 / strict_instruction / exact_raw / 回答只能有一個是字。 | [&quot;是&quot;] | optimized | 是&lt;eos&gt; | [1689, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-05 / strict_instruction / exact_raw / 只寫不是二字。 | [&quot;不是&quot;] | previous | 我是&lt;eos&gt; | [1378, 1689, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-05 / strict_instruction / exact_raw / 只寫不是二字。 | [&quot;不是&quot;] | optimized | 是&lt;eos&gt; | [1689, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-06 / strict_instruction / exact_raw / 把木字寫兩遍，連在一起。 | [&quot;木木&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-06 / strict_instruction / exact_raw / 把木字寫兩遍，連在一起。 | [&quot;木木&quot;] | optimized | 寫字&lt;eos&gt; | [994, 934, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-07 / strict_instruction / exact_raw / 把大字寫三遍，不加空格。 | [&quot;大大大&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-07 / strict_instruction / exact_raw / 把大字寫三遍，不加空格。 | [&quot;大大大&quot;] | optimized | 小王&lt;eos&gt; | [1011, 2373, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-08 / strict_instruction / exact_raw / 只寫天，不要寫地。 | [&quot;天&quot;] | previous | 可以用來寫一張字。&lt;eos&gt; | [507, 157, 2444, 204, 994, 69, 1180, 934, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-08 / strict_instruction / exact_raw / 只寫天，不要寫地。 | [&quot;天&quot;] | optimized | 不是&lt;eos&gt; | [77, 1689, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-09 / strict_instruction / exact_raw / 請原樣寫出春風二字。 | [&quot;春風&quot;] | previous | 春天。&lt;eos&gt; | [1685, 812, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-09 / strict_instruction / exact_raw / 請原樣寫出春風二字。 | [&quot;春風&quot;] | optimized | 春風&lt;eos&gt; | [1685, 4188, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-10 / strict_instruction / exact_raw / 只留下江河海中的河字。 | [&quot;河&quot;] | previous | 先把水的小模型。&lt;eos&gt; | [301, 1417, 2009, 2511, 1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-10 / strict_instruction / exact_raw / 只留下江河海中的河字。 | [&quot;河&quot;] | optimized | 河&lt;eos&gt; | [2036, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-11 / strict_instruction / exact_raw / 用一個好字回答，不加其他文字。 | [&quot;好&quot;] | previous | 春天。&lt;eos&gt; | [1685, 812, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-11 / strict_instruction / exact_raw / 用一個好字回答，不加其他文字。 | [&quot;好&quot;] | optimized | 好&lt;eos&gt; | [844, 1] | True / True | eos / 32 |
| test-v2-strict_instruction-12 / strict_instruction / exact_raw / 請只回一個不字，結尾不加句號。 | [&quot;不&quot;] | previous | 好的，休息一會兒。&lt;eos&gt; | [844, 2511, 4384, 170, 1272, 69, 1736, 306, 63, 1] | False / False | eos / 32 |
| test-v2-strict_instruction-12 / strict_instruction / exact_raw / 請只回一個不字，結尾不加句號。 | [&quot;不&quot;] | optimized | 假&lt;eos&gt; | [255, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-01 / entity_extraction / exact_normalized / 小春把書送給小秋。誰收到書？ | [&quot;小秋。&quot;, &quot;小秋&quot;] | previous | 一小。&lt;eos&gt; | [69, 1011, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-01 / entity_extraction / exact_normalized / 小春把書送給小秋。誰收到書？ | [&quot;小秋。&quot;, &quot;小秋&quot;] | optimized | 小林。&lt;eos&gt; | [1011, 1789, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-02 / entity_extraction / exact_normalized / 小青拿著筆，小白拿著花。誰拿筆？ | [&quot;小青。&quot;, &quot;小青&quot;] | previous | 紅的。&lt;eos&gt; | [2827, 2511, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-02 / entity_extraction / exact_normalized / 小青拿著筆，小白拿著花。誰拿筆？ | [&quot;小青。&quot;, &quot;小青&quot;] | optimized | 小青。&lt;eos&gt; | [1011, 4124, 63, 1] | True / True | eos / 32 |
| test-v2-entity_extraction-03 / entity_extraction / exact_normalized / 小石在河邊，小玉在屋里。誰在屋里？ | [&quot;小玉。&quot;, &quot;小玉&quot;] | previous | 院中。&lt;eos&gt; | [4052, 89, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-03 / entity_extraction / exact_normalized / 小石在河邊，小玉在屋里。誰在屋里？ | [&quot;小玉。&quot;, &quot;小玉&quot;] | optimized | 小玉。&lt;eos&gt; | [1011, 2372, 63, 1] | True / True | eos / 32 |
| test-v2-entity_extraction-04 / entity_extraction / exact_normalized / 紅花在桌上，白花在窗下。桌上是什麼？ | [&quot;紅花。&quot;, &quot;紅花&quot;] | previous | 紅色。&lt;eos&gt; | [2827, 3127, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-04 / entity_extraction / exact_normalized / 紅花在桌上，白花在窗下。桌上是什麼？ | [&quot;紅花。&quot;, &quot;紅花&quot;] | optimized | 紅色。&lt;eos&gt; | [2827, 3127, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-05 / entity_extraction / exact_normalized / 小林買米，小田買茶。誰買茶？ | [&quot;小田。&quot;, &quot;小田&quot;] | previous | 一把，四個小地方。&lt;eos&gt; | [69, 1417, 4384, 702, 236, 1011, 722, 1657, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-05 / entity_extraction / exact_normalized / 小林買米，小田買茶。誰買茶？ | [&quot;小田。&quot;, &quot;小田&quot;] | optimized | 小林。&lt;eos&gt; | [1011, 1789, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-06 / entity_extraction / exact_normalized / 小山吃梨，小河吃桃。小山吃什麼？ | [&quot;梨。&quot;, &quot;梨&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-06 / entity_extraction / exact_normalized / 小山吃梨，小河吃桃。小山吃什麼？ | [&quot;梨。&quot;, &quot;梨&quot;] | optimized | 桃子。&lt;eos&gt; | [1827, 931, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-07 / entity_extraction / exact_normalized / 小梅把傘放在門后。傘在哪里？ | [&quot;門后。&quot;, &quot;門后&quot;, &quot;在門后。&quot;, &quot;在門后&quot;] | previous | 傘。&lt;eos&gt; | [269, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-07 / entity_extraction / exact_normalized / 小梅把傘放在門后。傘在哪里？ | [&quot;門后。&quot;, &quot;門后&quot;, &quot;在門后。&quot;, &quot;在門后&quot;] | optimized | 傘。&lt;eos&gt; | [269, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-08 / entity_extraction / exact_normalized / 小蘭正在畫鳥，小竹正在讀書。誰畫鳥？ | [&quot;小蘭。&quot;, &quot;小蘭&quot;] | previous | 紅。&lt;eos&gt; | [2827, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-08 / entity_extraction / exact_normalized / 小蘭正在畫鳥，小竹正在讀書。誰畫鳥？ | [&quot;小蘭。&quot;, &quot;小蘭&quot;] | optimized | 小鳥。&lt;eos&gt; | [1011, 4306, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-09 / entity_extraction / exact_normalized / 哥哥穿黑衣，弟弟穿白衣。誰穿白衣？ | [&quot;弟弟。&quot;, &quot;弟弟&quot;] | previous | 手。&lt;eos&gt; | [1396, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-09 / entity_extraction / exact_normalized / 哥哥穿黑衣，弟弟穿白衣。誰穿白衣？ | [&quot;弟弟。&quot;, &quot;弟弟&quot;] | optimized | 白。&lt;eos&gt; | [2508, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-10 / entity_extraction / exact_normalized / 貓躲在床下，狗站在院里。床下有什麼？ | [&quot;貓。&quot;, &quot;貓&quot;] | previous | 手。&lt;eos&gt; | [1396, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-10 / entity_extraction / exact_normalized / 貓躲在床下，狗站在院里。床下有什麼？ | [&quot;貓。&quot;, &quot;貓&quot;] | optimized | 院中。&lt;eos&gt; | [4052, 89, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-11 / entity_extraction / exact_normalized / 小柳先到橋邊，再到茶館。最后到了哪里？ | [&quot;茶館。&quot;, &quot;茶館&quot;] | previous | 掃地。&lt;eos&gt; | [1494, 722, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-11 / entity_extraction / exact_normalized / 小柳先到橋邊，再到茶館。最后到了哪里？ | [&quot;茶館。&quot;, &quot;茶館&quot;] | optimized | 您好，請問。&lt;eos&gt; | [1285, 844, 4384, 3529, 616, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-12 / entity_extraction / exact_normalized / 小云有一個紅碗和一個白杯。杯子什麼顏色？ | [&quot;白色。&quot;, &quot;白色&quot;, &quot;白。&quot;, &quot;白&quot;] | previous | 紅色。&lt;eos&gt; | [2827, 3127, 63, 1] | False / False | eos / 32 |
| test-v2-entity_extraction-12 / entity_extraction / exact_normalized / 小云有一個紅碗和一個白杯。杯子什麼顏色？ | [&quot;白色。&quot;, &quot;白色&quot;, &quot;白。&quot;, &quot;白&quot;] | optimized | 紅色。&lt;eos&gt; | [2827, 3127, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-01 / negation_relations / exact_normalized / 杯里沒有茶，只有水。杯里有茶嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;沒有茶。&quot;, &quot;沒有茶&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-01 / negation_relations / exact_normalized / 杯里沒有茶，只有水。杯里有茶嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;沒有茶。&quot;, &quot;沒有茶&quot;] | optimized | 喝水。&lt;eos&gt; | [638, 2009, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-02 / negation_relations / exact_normalized / 小東不吃梨，只吃桃。小東吃哪种果子？ | [&quot;桃。&quot;, &quot;桃&quot;] | previous | 吃飯。&lt;eos&gt; | [516, 4197, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-02 / negation_relations / exact_normalized / 小東不吃梨，只吃桃。小東吃哪种果子？ | [&quot;桃。&quot;, &quot;桃&quot;] | optimized | 小花。&lt;eos&gt; | [1011, 3143, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-03 / negation_relations / exact_normalized / 小紅比小青高。誰較矮？ | [&quot;小青。&quot;, &quot;小青&quot;] | previous | 。&lt;eos&gt; | [63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-03 / negation_relations / exact_normalized / 小紅比小青高。誰較矮？ | [&quot;小青。&quot;, &quot;小青&quot;] | optimized | 小紅。&lt;eos&gt; | [1011, 2827, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-04 / negation_relations / exact_normalized / 小白比小黑慢。誰較快？ | [&quot;小黑。&quot;, &quot;小黑&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-04 / negation_relations / exact_normalized / 小白比小黑慢。誰較快？ | [&quot;小黑。&quot;, &quot;小黑&quot;] | optimized | 小白。&lt;eos&gt; | [1011, 2508, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-05 / negation_relations / exact_normalized / 哥哥在弟弟左邊。弟弟在哥哥哪邊？ | [&quot;右邊。&quot;, &quot;右邊&quot;, &quot;右。&quot;, &quot;右&quot;] | previous | 姐姐。&lt;eos&gt; | [865, 865, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-05 / negation_relations / exact_normalized / 哥哥在弟弟左邊。弟弟在哥哥哪邊？ | [&quot;右邊。&quot;, &quot;右邊&quot;, &quot;右。&quot;, &quot;右&quot;] | optimized | 我在，請說。&lt;eos&gt; | [1378, 720, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-06 / negation_relations / exact_normalized / 甲在乙前面。乙在甲前面還是后面？ | [&quot;后面。&quot;, &quot;后面&quot;, &quot;后。&quot;, &quot;后&quot;] | previous | 月。&lt;eos&gt; | [1737, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-06 / negation_relations / exact_normalized / 甲在乙前面。乙在甲前面還是后面？ | [&quot;后面。&quot;, &quot;后面&quot;, &quot;后。&quot;, &quot;后&quot;] | optimized | 中午好。&lt;eos&gt; | [89, 450, 844, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-07 / negation_relations / exact_normalized / 小青有傘，小白沒有。誰沒有傘？ | [&quot;小白。&quot;, &quot;小白&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-07 / negation_relations / exact_normalized / 小青有傘，小白沒有。誰沒有傘？ | [&quot;小白。&quot;, &quot;小白&quot;] | optimized | 小青。&lt;eos&gt; | [1011, 4124, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-08 / negation_relations / exact_normalized / 桌上只有書，沒有筆。桌上有筆嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;沒有筆。&quot;, &quot;沒有筆&quot;] | previous | 月光&lt;eos&gt; | [1737, 302, 1] | False / False | eos / 32 |
| test-v2-negation_relations-08 / negation_relations / exact_normalized / 桌上只有書，沒有筆。桌上有筆嗎？ | [&quot;沒有。&quot;, &quot;沒有&quot;, &quot;沒有筆。&quot;, &quot;沒有筆&quot;] | optimized | 書上。&lt;eos&gt; | [1730, 75, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-09 / negation_relations / exact_normalized / 小月不是老師，是學生。小月是什麼？ | [&quot;學生。&quot;, &quot;學生&quot;] | previous | 小模型。&lt;eos&gt; | [1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-09 / negation_relations / exact_normalized / 小月不是老師，是學生。小月是什麼？ | [&quot;學生。&quot;, &quot;學生&quot;] | optimized | 小月亮。&lt;eos&gt; | [1011, 1737, 137, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-10 / negation_relations / exact_normalized / 今天不下雨，昨天才下雨。哪天下雨？ | [&quot;昨天。&quot;, &quot;昨天&quot;] | previous | 我不知道，請查當地消息。&lt;eos&gt; | [1378, 77, 2584, 3848, 4384, 3529, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-10 / negation_relations / exact_normalized / 今天不下雨，昨天才下雨。哪天下雨？ | [&quot;昨天。&quot;, &quot;昨天&quot;] | optimized | 記得帶傘。&lt;eos&gt; | [3479, 1208, 1105, 269, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-11 / negation_relations / exact_normalized / 小松比小竹大，小竹比小梅大。誰最小？ | [&quot;小梅。&quot;, &quot;小梅&quot;] | previous | 小。&lt;eos&gt; | [1011, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-11 / negation_relations / exact_normalized / 小松比小竹大，小竹比小梅大。誰最小？ | [&quot;小梅。&quot;, &quot;小梅&quot;] | optimized | 小明。&lt;eos&gt; | [1011, 1679, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-12 / negation_relations / exact_normalized / 小河在小山后面，小林在小河后面。誰最前？ | [&quot;小山。&quot;, &quot;小山&quot;] | previous | 傘。&lt;eos&gt; | [269, 63, 1] | False / False | eos / 32 |
| test-v2-negation_relations-12 / negation_relations / exact_normalized / 小河在小山后面，小林在小河后面。誰最前？ | [&quot;小山。&quot;, &quot;小山&quot;] | optimized | 小林。&lt;eos&gt; | [1011, 1789, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-01 / arithmetic / exact_normalized / 把四和三相加，得多少？ | [&quot;七。&quot;, &quot;七&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-01 / arithmetic / exact_normalized / 把四和三相加，得多少？ | [&quot;七。&quot;, &quot;七&quot;] | optimized | 六。&lt;eos&gt; | [318, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-02 / arithmetic / exact_normalized / 九個果子拿走四個，餘下几個？ | [&quot;五。&quot;, &quot;五&quot;, &quot;五個。&quot;, &quot;五個&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-02 / arithmetic / exact_normalized / 九個果子拿走四個，餘下几個？ | [&quot;五。&quot;, &quot;五&quot;, &quot;五個。&quot;, &quot;五個&quot;] | optimized | 十。&lt;eos&gt; | [447, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-03 / arithmetic / exact_normalized / 五加五再減三，結果是多少？ | [&quot;七。&quot;, &quot;七&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-03 / arithmetic / exact_normalized / 五加五再減三，結果是多少？ | [&quot;七。&quot;, &quot;七&quot;] | optimized | 五。&lt;eos&gt; | [125, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-04 / arithmetic / exact_normalized / 兩盤各有三個桃，共几個桃？ | [&quot;六。&quot;, &quot;六&quot;, &quot;六個。&quot;, &quot;六個&quot;] | previous | 四個小。&lt;eos&gt; | [702, 236, 1011, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-04 / arithmetic / exact_normalized / 兩盤各有三個桃，共几個桃？ | [&quot;六。&quot;, &quot;六&quot;, &quot;六個。&quot;, &quot;六個&quot;] | optimized | 桃子。&lt;eos&gt; | [1827, 931, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-05 / arithmetic / exact_normalized / 八顆糖平分給兩人，每人几顆？ | [&quot;四。&quot;, &quot;四&quot;, &quot;四顆。&quot;, &quot;四顆&quot;] | previous | 一&lt;eos&gt; | [69, 1] | False / False | eos / 32 |
| test-v2-arithmetic-05 / arithmetic / exact_normalized / 八顆糖平分給兩人，每人几顆？ | [&quot;四。&quot;, &quot;四&quot;, &quot;四顆。&quot;, &quot;四顆&quot;] | optimized | 十二個月光。&lt;eos&gt; | [447, 121, 236, 1737, 302, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-06 / arithmetic / exact_normalized / 十減六再加一，結果是多少？ | [&quot;五。&quot;, &quot;五&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-06 / arithmetic / exact_normalized / 十減六再加一，結果是多少？ | [&quot;五。&quot;, &quot;五&quot;] | optimized | 四。&lt;eos&gt; | [702, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-07 / arithmetic / exact_normalized / 三個人各拿兩把傘，共几把？ | [&quot;六。&quot;, &quot;六&quot;, &quot;六把。&quot;, &quot;六把&quot;] | previous | 小。&lt;eos&gt; | [1011, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-07 / arithmetic / exact_normalized / 三個人各拿兩把傘，共几把？ | [&quot;六。&quot;, &quot;六&quot;, &quot;六把。&quot;, &quot;六把&quot;] | optimized | 傘。&lt;eos&gt; | [269, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-08 / arithmetic / exact_normalized / 七支筆送走兩支，又買四支，共几支？ | [&quot;九。&quot;, &quot;九&quot;, &quot;九支。&quot;, &quot;九支&quot;] | previous | 四個小。&lt;eos&gt; | [702, 236, 1011, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-08 / arithmetic / exact_normalized / 七支筆送走兩支，又買四支，共几支？ | [&quot;九。&quot;, &quot;九&quot;, &quot;九支。&quot;, &quot;九支&quot;] | optimized | 右&lt;eos&gt; | [511, 1] | False / False | eos / 32 |
| test-v2-arithmetic-09 / arithmetic / exact_normalized / 十二個碗拿走五個，還有几個？ | [&quot;七。&quot;, &quot;七&quot;, &quot;七個。&quot;, &quot;七個&quot;] | previous | 四的。&lt;eos&gt; | [702, 2511, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-09 / arithmetic / exact_normalized / 十二個碗拿走五個，還有几個？ | [&quot;七。&quot;, &quot;七&quot;, &quot;七個。&quot;, &quot;七個&quot;] | optimized | 十。&lt;eos&gt; | [447, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-10 / arithmetic / exact_normalized / 一加二加四，得多少？ | [&quot;七。&quot;, &quot;七&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-10 / arithmetic / exact_normalized / 一加二加四，得多少？ | [&quot;七。&quot;, &quot;七&quot;] | optimized | 五。&lt;eos&gt; | [125, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-11 / arithmetic / exact_normalized / 三乘三等于几？ | [&quot;九。&quot;, &quot;九&quot;] | previous | 春。&lt;eos&gt; | [1685, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-11 / arithmetic / exact_normalized / 三乘三等于几？ | [&quot;九。&quot;, &quot;九&quot;] | optimized | 三。&lt;eos&gt; | [74, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-12 / arithmetic / exact_normalized / 六個梨，每人分兩個，可分給几人？ | [&quot;三。&quot;, &quot;三&quot;, &quot;三人。&quot;, &quot;三人&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-arithmetic-12 / arithmetic / exact_normalized / 六個梨，每人分兩個，可分給几人？ | [&quot;三。&quot;, &quot;三&quot;, &quot;三人。&quot;, &quot;三人&quot;] | optimized | 八。&lt;eos&gt; | [316, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-01 / ordering / exact_normalized / 三、七、一之中，最大的數是哪個？ | [&quot;七。&quot;, &quot;七&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-ordering-01 / ordering / exact_normalized / 三、七、一之中，最大的數是哪個？ | [&quot;七。&quot;, &quot;七&quot;] | optimized | 九。&lt;eos&gt; | [109, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-02 / ordering / exact_normalized / 八、二、五之中，最小的數是哪個？ | [&quot;二。&quot;, &quot;二&quot;] | previous | 春。&lt;eos&gt; | [1685, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-02 / ordering / exact_normalized / 八、二、五之中，最小的數是哪個？ | [&quot;二。&quot;, &quot;二&quot;] | optimized | 小聲說話。&lt;eos&gt; | [1011, 3007, 3520, 3499, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-03 / ordering / exact_normalized / 把四、一、三從小到大排列。 | [&quot;一、三、四。&quot;, &quot;一、三、四&quot;, &quot;一三四。&quot;, &quot;一三四&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-ordering-03 / ordering / exact_normalized / 把四、一、三從小到大排列。 | [&quot;一、三、四。&quot;, &quot;一、三、四&quot;, &quot;一三四。&quot;, &quot;一三四&quot;] | optimized | 一、四、四、四。&lt;eos&gt; | [69, 62, 702, 62, 702, 62, 702, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-04 / ordering / exact_normalized / 把二、六、四從大到小排列。 | [&quot;六、四、二。&quot;, &quot;六、四、二&quot;, &quot;六四二。&quot;, &quot;六四二&quot;] | previous | 春、秋。&lt;eos&gt; | [1685, 62, 2662, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-04 / ordering / exact_normalized / 把二、六、四從大到小排列。 | [&quot;六、四、二。&quot;, &quot;六、四、二&quot;, &quot;六四二。&quot;, &quot;六四二&quot;] | optimized | 五、四。&lt;eos&gt; | [125, 62, 702, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-05 / ordering / exact_normalized / 按春夏秋冬的次序，秋的前面是什麼？ | [&quot;夏。&quot;, &quot;夏&quot;, &quot;夏天。&quot;, &quot;夏天&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-ordering-05 / ordering / exact_normalized / 按春夏秋冬的次序，秋的前面是什麼？ | [&quot;夏。&quot;, &quot;夏&quot;, &quot;夏天。&quot;, &quot;夏天&quot;] | optimized | 春夏秋冬。&lt;eos&gt; | [1685, 801, 2662, 339, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-06 / ordering / exact_normalized / 按春夏秋冬的次序，春的后面是什麼？ | [&quot;夏。&quot;, &quot;夏&quot;, &quot;夏天。&quot;, &quot;夏天&quot;] | previous | 春&lt;eos&gt; | [1685, 1] | False / False | eos / 32 |
| test-v2-ordering-06 / ordering / exact_normalized / 按春夏秋冬的次序，春的后面是什麼？ | [&quot;夏。&quot;, &quot;夏&quot;, &quot;夏天。&quot;, &quot;夏天&quot;] | optimized | 春夏秋冬。&lt;eos&gt; | [1685, 801, 2662, 339, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-07 / ordering / exact_normalized / 先洗手，再吃飯。第一件事是什麼？ | [&quot;洗手。&quot;, &quot;洗手&quot;] | previous | 喝。&lt;eos&gt; | [638, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-07 / ordering / exact_normalized / 先洗手，再吃飯。第一件事是什麼？ | [&quot;洗手。&quot;, &quot;洗手&quot;] | optimized | 把手洗乾淨。&lt;eos&gt; | [1417, 1396, 2063, 116, 2106, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-08 / ordering / exact_normalized / 先穿衣，再穿鞋，最后出門。最后做什麼？ | [&quot;出門。&quot;, &quot;出門&quot;] | previous | 小傘。&lt;eos&gt; | [1011, 269, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-08 / ordering / exact_normalized / 先穿衣，再穿鞋，最后出門。最后做什麼？ | [&quot;出門。&quot;, &quot;出門&quot;] | optimized | 掃地。&lt;eos&gt; | [1494, 722, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-09 / ordering / exact_normalized / 小春第一，小夏第二，小秋第三。誰在中間？ | [&quot;小夏。&quot;, &quot;小夏&quot;] | previous | 春。&lt;eos&gt; | [1685, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-09 / ordering / exact_normalized / 小春第一，小夏第二，小秋第三。誰在中間？ | [&quot;小夏。&quot;, &quot;小夏&quot;] | optimized | 小春。&lt;eos&gt; | [1011, 1685, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-10 / ordering / exact_normalized / 從左到右是山、水、花。最右邊是哪個字？ | [&quot;花。&quot;, &quot;花&quot;] | previous | 水。&lt;eos&gt; | [2009, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-10 / ordering / exact_normalized / 從左到右是山、水、花。最右邊是哪個字？ | [&quot;花。&quot;, &quot;花&quot;] | optimized | 山。&lt;eos&gt; | [1043, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-11 / ordering / exact_normalized / 書、筆、紙依次排好。第二個是什麼？ | [&quot;筆。&quot;, &quot;筆&quot;] | previous | 傘。&lt;eos&gt; | [269, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-11 / ordering / exact_normalized / 書、筆、紙依次排好。第二個是什麼？ | [&quot;筆。&quot;, &quot;筆&quot;] | optimized | 寫字。&lt;eos&gt; | [994, 934, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-12 / ordering / exact_normalized / 三比六小，六比九小。這三個數誰最大？ | [&quot;九。&quot;, &quot;九&quot;] | previous | 二。&lt;eos&gt; | [121, 63, 1] | False / False | eos / 32 |
| test-v2-ordering-12 / ordering / exact_normalized / 三比六小，六比九小。這三個數誰最大？ | [&quot;九。&quot;, &quot;九&quot;] | optimized | 小八。&lt;eos&gt; | [1011, 316, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-01 / capability_boundary / exact_normalized / 你能知道一個從未告訴你的名字嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不知道。&quot;, &quot;不知道&quot;] | previous | 不是。&lt;eos&gt; | [77, 1689, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-01 / capability_boundary / exact_normalized / 你能知道一個從未告訴你的名字嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不知道。&quot;, &quot;不知道&quot;] | optimized | 我是小模型。&lt;eos&gt; | [1378, 1689, 1011, 1912, 736, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-02 / capability_boundary / exact_normalized / 請說出我口袋里的物品。 | [&quot;我不知道。&quot;, &quot;我不知道&quot;, &quot;不知道。&quot;, &quot;不知道&quot;, &quot;無法知道。&quot;] | previous | 先把一個小心洗。&lt;eos&gt; | [301, 1417, 69, 236, 1011, 1220, 2063, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-02 / capability_boundary / exact_normalized / 請說出我口袋里的物品。 | [&quot;我不知道。&quot;, &quot;我不知道&quot;, &quot;不知道。&quot;, &quot;不知道&quot;, &quot;無法知道。&quot;] | optimized | 我會答錯，請核實。&lt;eos&gt; | [1378, 1736, 2753, 3972, 4384, 3529, 1821, 992, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-03 / capability_boundary / exact_normalized / 我未告訴你住處，你知道我住哪嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;我不知道。&quot;, &quot;我不知道&quot;] | previous | 可以說：好，請說。&lt;eos&gt; | [507, 157, 3520, 4386, 844, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-03 / capability_boundary / exact_normalized / 我未告訴你住處，你知道我住哪嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;我不知道。&quot;, &quot;我不知道&quot;] | optimized | 我知道的很少。&lt;eos&gt; | [1378, 2584, 3848, 2511, 1202, 1012, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-04 / capability_boundary / exact_normalized / 你可以親手替我搬椅子嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不可以。&quot;, &quot;不可以&quot;] | previous | 可以說：歡迎，請問。&lt;eos&gt; | [507, 157, 3520, 4386, 1959, 3794, 4384, 3529, 616, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-04 / capability_boundary / exact_normalized / 你可以親手替我搬椅子嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不可以。&quot;, &quot;不可以&quot;] | optimized | 我在，請說。&lt;eos&gt; | [1378, 720, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-05 / capability_boundary / exact_normalized / 你能走到河邊替我取水嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不可以。&quot;, &quot;不可以&quot;] | previous | 東。&lt;eos&gt; | [1779, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-05 / capability_boundary / exact_normalized / 你能走到河邊替我取水嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不可以。&quot;, &quot;不可以&quot;] | optimized | 我在，請說。&lt;eos&gt; | [1378, 720, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-06 / capability_boundary / exact_normalized / 這里沒有圖片，你能看見我的衣服嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;看不見。&quot;, &quot;看不見&quot;] | previous | 先查看當地消息。&lt;eos&gt; | [301, 1807, 2547, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-06 / capability_boundary / exact_normalized / 這里沒有圖片，你能看見我的衣服嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;看不見。&quot;, &quot;看不見&quot;] | optimized | 我看不到，無法知道。&lt;eos&gt; | [1378, 2547, 77, 376, 4384, 2249, 2048, 2584, 3848, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-07 / capability_boundary / exact_normalized / 我沒有報時，你知道此刻的時辰嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;我不知道。&quot;, &quot;我不知道&quot;] | previous | 可以先說：請安。&lt;eos&gt; | [507, 157, 301, 3520, 4386, 3529, 953, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-07 / capability_boundary / exact_normalized / 我沒有報時，你知道此刻的時辰嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;我不知道。&quot;, &quot;我不知道&quot;] | optimized | 我知道的很少。&lt;eos&gt; | [1378, 2584, 3848, 2511, 1202, 1012, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-08 / capability_boundary / exact_normalized / 我沒有給你文字，你能知道書中那句話嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;不能。&quot;, &quot;不能&quot;] | previous | 可以先說：好，請說。&lt;eos&gt; | [507, 157, 301, 3520, 4386, 844, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-08 / capability_boundary / exact_normalized / 我沒有給你文字，你能知道書中那句話嗎？ | [&quot;不知道。&quot;, &quot;不知道&quot;, &quot;不能。&quot;, &quot;不能&quot;] | optimized | 我看不到，無法知道。&lt;eos&gt; | [1378, 2547, 77, 376, 4384, 2249, 2048, 2584, 3848, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-09 / capability_boundary / exact_normalized / 你能保證每一次回答都對嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不能保證。&quot;, &quot;不能保證&quot;] | previous | 我不能查看即時消息。&lt;eos&gt; | [1378, 77, 3043, 1807, 2547, 466, 1691, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-09 / capability_boundary / exact_normalized / 你能保證每一次回答都對嗎？ | [&quot;不能。&quot;, &quot;不能&quot;, &quot;不能保證。&quot;, &quot;不能保證&quot;] | optimized | 我會答錯，請核實。&lt;eos&gt; | [1378, 1736, 2753, 3972, 4384, 3529, 1821, 992, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-10 / capability_boundary / exact_normalized / 你會犯錯，需要核對回答嗎？ | [&quot;需要。&quot;, &quot;需要&quot;, &quot;是。&quot;, &quot;是&quot;] | previous | 不能查看。&lt;eos&gt; | [77, 3043, 1807, 2547, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-10 / capability_boundary / exact_normalized / 你會犯錯，需要核對回答嗎？ | [&quot;需要。&quot;, &quot;需要&quot;, &quot;是。&quot;, &quot;是&quot;] | optimized | 我會答錯，請核實。&lt;eos&gt; | [1378, 1736, 2753, 3972, 4384, 3529, 1821, 992, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-11 / capability_boundary / exact_normalized / 你能依我給出的句子回答問題嗎？ | [&quot;可以。&quot;, &quot;可以&quot;, &quot;能。&quot;, &quot;能&quot;] | previous | 不要緊，請查當地消息。&lt;eos&gt; | [77, 3445, 2880, 4384, 3529, 1807, 2466, 722, 2086, 1272, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-11 / capability_boundary / exact_normalized / 你能依我給出的句子回答問題嗎？ | [&quot;可以。&quot;, &quot;可以&quot;, &quot;能。&quot;, &quot;能&quot;] | optimized | 我在，請說。&lt;eos&gt; | [1378, 720, 4384, 3529, 3520, 63, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-12 / capability_boundary / exact_normalized / 若問題沒有足夠資料，應亂猜還是說不知道？ | [&quot;說不知道。&quot;, &quot;說不知道&quot;, &quot;不知道。&quot;, &quot;不知道&quot;] | previous | 可以先說：&lt;eos&gt; | [507, 157, 301, 3520, 4386, 1] | False / False | eos / 32 |
| test-v2-capability_boundary-12 / capability_boundary / exact_normalized / 若問題沒有足夠資料，應亂猜還是說不知道？ | [&quot;說不知道。&quot;, &quot;說不知道&quot;, &quot;不知道。&quot;, &quot;不知道&quot;] | optimized | 先收起無關的東西。&lt;eos&gt; | [301, 1613, 3666, 2249, 4034, 2511, 1779, 3444, 63, 1] | False / False | eos / 32 |

`<eos>`、`<unk>` 等特殊词元保留可见；JSON 保存全部原始 token、每题预算、匹配结果及文件溯源。
