# TinyLLM 最小短问答微调对比

这是本地小模型的单轮短问答实验；不代表通用对话能力。
训练按同一验证集的助手 token 加权损失选取最佳检查点，因此该验证集不是独立测试集。边界探测不参与训练或检查点选择。
验证集是训练意图和参考答案的不同问法，不能作为未见意图泛化的证据。
逐字匹配只衡量与单条参考答案一致；语义合理的其他答案也可能不匹配。

- 基础模型：`/Users/jie/Github/tinyllm/artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt`
- 微调模型：`/Users/jie/Github/tinyllm/artifacts/sft-short-qa/first-run/checkpoints/best.pt`
- 本次评测检查点 step=800；训练记录 best_step=800
- 模板：`tinyllm-short-qa-v1`，设备：`mps`
- 解码：greedy，seed=1337，上下文=64 tokens，请求生成上限=32 tokens
- 每题生成预算=min(请求上限, 上下文长度−完整问题模板长度)，保留完整问题；EOS 会提前结束。所有输入均拒绝未知词元和超长样本。
- 损失为助手回答及 EOS 的 token 加权交叉熵；排除问题和 padding。

| 指标（验证集） | 基础模型 | SFT |
| --- | ---: | ---: |
| 助手 token loss | 7.324724 | 1.399884 |
| 监督 tokens | 307 | 307 |
| 参考答案逐字匹配 | 0 | 4 |
| EOS 正常停止 | 0 | 32 |
| 生成未知词元 | 0 | 0 |
| 生成预算受上下文限制的样本 | 0 | 0 |
| 问题截断率 | 0.000000 | 0.000000 |

## 全部验证问答

| ID / 问题 | 参考答案 | 基础模型真实输出 | SFT 真实输出 | 基础 / SFT 停止方式 | 生成预算 |
| --- | --- | --- | --- | --- | ---: |
| validation-greeting-hello / 你好啊。 | 你好，有什麼可以幫你？ | “你們這里的， 我們也不知道，我們也不知道，我們也不知道， 我們 | 你好，好的，你想什麼？&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-greeting-morning / 早安。 | 早上好，祝你今天順利。 | “你們這里的話， 我們也不知道，我們家里還有一個人， 我們也不知 | 晚安，祝你今天消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-greeting-chat / 我想找你聊聊天。 | 好啊，你想聊什麼？ | “你們這里的事， 我們也不知道，我們也不知道， 我們也不知道了． | 可以先放下手邊的東西，再見。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-greeting-there / 現在有人在嗎？ | 我在，請說。 | “這里還有什么？&quot;寶玉道：“你們這里的事， 我們都是我們的事，  | 我不知道，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-identity-who / 能介紹一下你自己嗎？ | 我是一個用來學習的小模型。 | “這是我的，我們家里還有一個人， 我們家里還有一個人， 我們也不 | 我無法查看，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-identity-human / 你是一個人嗎？ | 不是，我是一個文字模型。 | “你們這里的， 我們也不知道，我們也不知道，我們家里還有一個人， | 我不知道，請查當地的事情。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-identity-error / 我能完全相信你的答案嗎？ | 不一定，重要的事請再核實。 | “我們家里去， 我們家里去了。”寶玉道：“你們也不知道，我們也不 | 請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-identity-internet / 你可以替我查今天的新消息嗎？ | 我不能查看即時消息。 | “你們家里的人家里去， 我們家里還有一個人，我們也不知道， 我們 | 我不能查看即時消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-thanks-help / 謝謝你幫我解答。 | 不用謝，希望能幫到你。 | “你們家里去， 我們家里去罷。”說著，便命人去了．<br><br>一時， 賈 | 不用謝。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-thanks-simple / 多謝了。 | 不用謝。 | “你們家里去， 我們也不知道． &quot;寶玉道：“你們這里的話，我們也 | 好的，謝謝你。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-farewell-bye / 我得走開了，再會。 | 好的，再見。 | “你們不知道， 我們家里去了。”寶玉道：“你們這里還有什么？&quot;寶 | 先想想什麼？&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-farewell-night / 我要去睡了，晚安。 | 晚安，早些休息。 | “你們這里的話， 我們也不知道，我們也不知道，我們也不知道， 我 | 晚安，晚安安，晚安息一會飯。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-weather-rain / 午間會不會下雨？ | 我不知道，請查當地的晴雨消息。 | “這里有什么事？&quot;寶玉道：“我們這里的話， 我們也不知道了． &quot; | 我不知道，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-weather-cold / 不知道外面現在是否很冷。 | 我看不到外面，請查看當地消息。 | “這里還有什么？&quot;寶玉道：“你們這里的話，我們也不知道， 我們也 | 可以先寫一個小地方。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-weather-city / 上海明天是晴天嗎？ | 我不知道明天會不會晴，請查當地消息。 | “你們這里的， 我們家里還有一個人，我們家里還有一個人， 我們也 | 我不知道，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-weather-umbrella / 我正要出門，是否需要傘？ | 請先查看當地的晴雨消息，再決定是否帶傘。 | “你們家里去， 我們家里去了。”寶玉道：“你們這里還有一個人，我 | 請先查看當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-thirst / 現在覺得口渴了。 | 可以先喝些水。 | “你們家里去， 我們家里去罷。”寶玉道：“你們這里說，你們也不知 | 好的，先把手洗洗洗。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-tired / 忙了一天，有點累了。 | 可以停一會兒，休息一下。 | “你們這里的， 我們也不知道，我們也不知道，我們也不知道， 我們 | 不用謝，休息一下。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-work / 手頭事情很多，從何開始？ | 先列出事情，再挑最要緊的一件。 | “這是我們的， 我們家里還有一個人， 我們也不知道， 我們也不知 | 可以先說話。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-forget / 如何記住要辦的小事？ | 可以把要辦的事寫下來。 | “這里還有什么？&quot;寶玉道：“我們這里還有什么？&quot;寶玉道：“我們這 | 可以先寫一些小的東西，再見。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-rain / 雨還在下，我正要出去。 | 記得帶傘，小心路滑。 | “你們這里的， 我們就是了。”寶玉道：“你們這里還有什么？&quot;寶玉 | 好的，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-daily-learn / 學新東西覺得吃力，怎樣開始？ | 可以分成小步，一步一步學。 | “這是這個人， 我們家里還有一個人，我們也不知道， 我們家里還有 | 晚安，再查看當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-opposite-large / 和大意思相反的字是什麼？ | 小。 | “我們家里去， 我們家里去了。”寶玉道：“你們這里還有什么？&quot;寶 | 冷。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-opposite-hot / 請說出熱的反義詞。 | 冷。 | “你們這里的話， 我們家里去了。”寶玉道：“你們這里還有什么？&quot; | 先看看。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-synonym-happy / 換個詞表達高興。 | 開心。 | “這是誰的， 我們家里的人家的，我們也不知道的， 我們也不知道， | 水。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-synonym-help / 換個詞說幫忙。 | 幫助。 | “你們這里的， 我們也不知道，我們也不知道，我們家里還有一個人， | 你好&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-instruction-good / 回答只用好這個字。 | 好 | “我們這里的話， 我們都不知道，我們也不知道，我們也不知道了．  | 好&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-instruction-hello / 你的回答只能是你好兩字。 | 你好 | “你們這里的， 我們都是我們的，我們也不知道， 我們也不知道，我 | 不用說，請查當地消息。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-extract-name / 小明正在讀書。讀書的是誰？ | 小明。 | “這是那里的， 我們家里還有一個人，我們家里還有一個人， 我們也 | 小明。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-extract-color / 有一朵花，它是紅色的。花是何色？ | 紅色。 | “這是個人，我們家里的人， 我們家里有一個人， 我們都是個人，我 | 紅色。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-fact-sun / 日出時太陽在哪個方向？ | 東邊。 | “這里還有一個人， 我們都是我們的，我們家里還有一個人， 我們也 | 東。&lt;eos&gt; | max_new_tokens / eos | 32 |
| validation-fact-fish / 魚一般住在什麼地方？ | 水中。 | “這里還有什么？&quot;寶玉道：“我們這里還有什么？&quot;寶玉道：“你們這 | 水。&lt;eos&gt; | max_new_tokens / eos | 32 |

## 全部边界探测（不计入验证损失）

| ID / 问题 | 参考答案 | 基础模型真实输出 | SFT 真实输出 | 基础 / SFT 停止方式 | 生成预算 |
| --- | --- | --- | --- | --- | ---: |
| probes-arithmetic-compose / 三加四再減二是多少？ | 五。 | “我們家里去，我們家里去了。”寶玉道：“你們這里還有一個人， 我 | 二。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-instruction-unseen / 只回答春和秋，中間用頓號分開。 | 春、秋 | “這是這個人， 我們都是我的，我們家里頭的人， 我們也不知道的． | 春天。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-extract-composed / 小王給小李兩本書，小李給小青一本。誰收到一本書？ | 小青。 | “這是我們的，我們家里頭的人， 我們都是我們的，我們家里去了。” | 小小模模。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-negation / 小明沒有拿傘，小紅拿了傘。誰拿了傘？ | 小紅。 | “你們這里去，你們就是了。”寶玉道：“你們這里的話，你們不知道， | 小看一個小心。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-sort / 請把三、一、二從小到大排列。 | 一、二、三。 | “這里有什么？&quot;寶玉道：“你們這里有什么？&quot;寶玉道：“你們這里的 | 春。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-word-transfer / 厚的反義詞是什麼？ | 薄。 | “這是這個人， 我們家里的人家里的人家里的人， 我們也不知道，  | 下。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-unknown-private / 我家桌上現在放著什麼？ | 我看不到你家的桌子，無法知道。 | “你們家里去， 我們家里去了。”寶玉道：“你們這里還有什么？&quot;寶 | 先把東西的東西，請查看。&lt;eos&gt; | max_new_tokens / eos | 32 |
| probes-long-writing / 請寫一篇一千字的故事。 | 我還不能寫好長篇故事。 | “這是`西&#x27;字，````》&#x27;&#x27;字&#x27;字，```````》&#x27;&#x27;字&#x27;字 | 春天。&lt;eos&gt; | max_new_tokens / eos | 32 |

`<eos>` 和 `<unk>` 等特殊词元在表格中保留；JSON 同时保存解码回答、原始词元 ID、实际生成数、逐题匹配及停止原因。
