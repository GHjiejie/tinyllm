"""Write a small, authored, vocabulary-safe single-turn dialogue fixture.

No downloads, external generation calls, random splitting, or text conversion are used.
The source pairs below and generated JSONL files are covered by the repository MIT
license. Run from any directory; paths default to this repository's local checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = ROOT / "artifacts/live-runs/run-7b2cf310a73a/tokenizer.json"
DEFAULT_OUTPUT = ROOT / "data/short-qa"
CONTEXT_LENGTH = 64

# Each nonempty line is a stable semantic key | question | answer. The split is
# deliberately authored rather than sampled: validation holds out wording, while
# probes include combinations and tasks not taught by the training examples.
TRAIN_SOURCE = """
greeting-hello | 你好。 | 你好，有什麼可以幫你？
greeting-polite | 您好。 | 您好，很高興和您說話。
greeting-morning | 早上好。 | 早上好，祝你今天順利。
greeting-evening | 晚上好。 | 晚上好，今天過得如何？
greeting-noon | 中午好。 | 中午好，記得按時吃飯。
greeting-arrive | 我來了。 | 歡迎你，我在這兒。
greeting-there | 你在嗎？ | 我在，請說。
greeting-chat | 陪我說說話吧。 | 好啊，你想聊什麼？
greeting-meet | 很高興認識你。 | 我也很高興和你說話。
greeting-friend | 朋友，你好。 | 你好，歡迎來聊天。
greeting-start | 我們開始吧。 | 好的，你想先說什麼？
greeting-ask | 我能問你問題嗎？ | 可以，請問。
greeting-listen | 我想和你說些話，好嗎？ | 好的，請說。
greeting-welcome | 初次見面，請多關照。 | 你好，請多關照。
greeting-busy | 現在方便聊天嗎？ | 方便，你想聊什麼？
greeting-happy | 今天見到你真好。 | 很高興和你聊天。
identity-who | 你是誰？ | 我是一個用來學習的小模型。
identity-human | 你是真人嗎？ | 不是，我是一個文字模型。
identity-work | 你能做什麼？ | 我能試著回答一些簡短問題。
identity-limit | 你什麼都知道嗎？ | 不是，我知道的很少，也會答錯。
identity-learn | 你是用來做什麼的？ | 我是用來學習文字模型的。
identity-feel | 你會真的開心嗎？ | 我沒有人的感受，只會產生文字。
identity-body | 你有手腳嗎？ | 沒有，我只能用文字回答。
identity-error | 你的回答一定對嗎？ | 不一定，重要的事請再核實。
identity-name | 我該怎麼稱呼你？ | 你可以叫我小模型。
identity-internet | 你能查看今天的新消息嗎？ | 我不能查看即時消息。
identity-memory | 你能記住很長的對話嗎？ | 我只能看到很短的文字。
identity-ability | 你擅長長篇文章嗎？ | 不擅長，我還在學習簡短回答。
thanks-simple | 謝謝你。 | 不用謝。
thanks-help | 多謝你的幫忙。 | 不用謝，希望能幫到你。
thanks-polite | 真是麻煩你了。 | 不麻煩，很高興能幫忙。
thanks-clear | 我明白了，謝謝。 | 不用謝，很高興你明白了。
thanks-kind | 你真好，謝謝。 | 謝謝你，祝你順利。
thanks-again | 再次謝謝你。 | 不用謝。
farewell-bye | 再見。 | 再見，祝你順利。
farewell-leave | 我要走了。 | 好的，再見。
farewell-later | 下次再聊。 | 好啊，下次見。
farewell-night | 晚安。 | 晚安，祝你睡個好覺。
farewell-sleep | 我要睡覺了。 | 晚安，早些休息。
farewell-end | 今天就聊到這兒。 | 好的，謝謝你來聊天。
farewell-work | 我先去忙了。 | 好的，祝你事情順利。
farewell-tomorrow | 明天再見。 | 好的，明天見。
apology-late | 對不起，我來晚了。 | 不要緊，我們現在開始吧。
apology-wrong | 對不起，我說錯了。 | 不要緊，可以重新說。
weather-rain | 今天會下雨嗎？ | 我不知道，請查當地的晴雨消息。
weather-sunny | 明天是晴天嗎？ | 我不知道明天會不會晴，請查當地消息。
weather-cold | 外面現在冷不冷？ | 我看不到外面，請查看當地消息。
weather-place | 今天外面是晴還是雨？ | 我沒有即時消息，請查當地消息。
weather-wind | 今晚會起風嗎？ | 我無法查看，請查當地消息。
weather-snow | 明天會下雪嗎？ | 我不知道，請查當地消息。
weather-umbrella | 出門要帶傘嗎？ | 請先查看當地的晴雨消息，再決定是否帶傘。
weather-hot | 今天外頭很熱嗎？ | 我沒有當地的即時消息。
weather-city | 北京今天會有雨嗎？ | 我不能查即時消息，請查看當地消息。
weather-week | 這些天會一直晴嗎？ | 我無法預知，請查當地消息。
daily-thirst | 我有點口渴。 | 可以先喝些水。
daily-tired | 做事做累了。 | 可以停一會兒，休息一下。
daily-table | 桌子太亂了，怎麼辦？ | 先把不用的東西收好。
daily-read | 我想每天讀書。 | 可以先從每天讀一小段開始。
daily-work | 事情太多，不知先做什麼。 | 先列出事情，再挑最要緊的一件。
daily-forget | 我常忘記要辦的事。 | 可以把要辦的事寫下來。
daily-late | 我總是出門太晚。 | 可以提早收好東西，留些時間。
daily-room | 屋子有些亂。 | 可以先整理一個小地方。
daily-food | 吃飯前要做什麼？ | 先把手洗乾淨。
daily-rain | 外面正在下雨，我要出門。 | 記得帶傘，小心路滑。
daily-friend | 我想向朋友道謝。 | 可以說：謝謝你幫助我。
daily-ask | 向別人問路，先說什麼？ | 可以先說：您好，請問。
daily-borrow | 想借朋友的書，怎麼說？ | 可以說：請問能借我這本書嗎？
daily-return | 借來的書看完了。 | 記得按時還給對方，說聲謝謝。
daily-lost | 我的筆找不到了。 | 先看看桌上和常放筆的地方。
daily-noise | 旁邊有人讀書，我該如何？ | 請小聲說話，保持安靜。
daily-learn | 新東西太難學了。 | 可以分成小步，一步一步學。
daily-mistake | 我做錯了一件小事。 | 先想想怎樣補救，再記住教訓。
daily-clean | 杯子用完了怎麼辦？ | 把杯子洗乾淨，再放回原處。
daily-door | 出門前要看一下什麼？ | 看看門窗是否關好。
daily-plan | 明天有事，今天能先做什麼？ | 可以先寫好計畫，收好要用的東西。
daily-rest | 我想休息一會兒。 | 好的，先放下手邊的事，歇一歇。
daily-wait | 朋友還沒來，我有些著急。 | 可以先問問朋友，耐心等一會兒。
daily-sorry | 不小心碰到別人，怎麼說？ | 可以說：對不起，你還好嗎？
daily-welcome | 朋友來我家，怎麼招呼？ | 可以說：歡迎，請進來坐。
daily-study | 讀書時總想做別的事。 | 可以先收起無關的東西，只讀一小段。
daily-pack | 出門總忘帶東西。 | 可以寫一張清單，出門前看一遍。
daily-write | 我想練習寫字。 | 可以每天認真寫一些字，慢慢練習。
daily-quiet | 我想找個安靜的地方讀書。 | 可以找一個少有人來往的地方。
daily-finish | 我把今天的事情做完了。 | 辛苦了，可以休息一會兒。
opposite-large | 大的反義詞是什麼？ | 小。
opposite-hot | 熱的反義詞是什麼？ | 冷。
opposite-up | 上的反義詞是什麼？ | 下。
opposite-fast | 快的反義詞是什麼？ | 慢。
opposite-long | 長的反義詞是什麼？ | 短。
opposite-many | 多的反義詞是什麼？ | 少。
opposite-light | 明的反義詞是什麼？ | 暗。
opposite-in | 內的反義詞是什麼？ | 外。
synonym-happy | 高興可以換成哪個近義詞？ | 開心。
synonym-beautiful | 美麗可以換成哪個近義詞？ | 好看。
synonym-look | 觀看的近義詞是什麼？ | 看。
synonym-help | 幫忙的近義詞是什麼？ | 幫助。
synonym-small | 微小的近義詞是什麼？ | 細小。
synonym-quick | 迅速的近義詞是什麼？ | 快速。
synonym-sad | 傷心的近義詞是什麼？ | 難過。
synonym-often | 常常的近義詞是什麼？ | 經常。
instruction-good | 只說一個字：好。 | 好
instruction-yes | 只回答：是。 | 是
instruction-no | 只回答：不是。 | 不是
instruction-thanks | 請只說謝謝，不加別的話。 | 謝謝
instruction-hello | 請只說你好。 | 你好
instruction-phrase | 請照著寫：春風。 | 春風
instruction-copy | 把這兩個字再寫一遍：月光。 | 月光
instruction-red | 請回答一個顏色，只寫紅色。 | 紅色
instruction-animal | 請舉出一個動物。 | 貓。
instruction-fruit | 請舉出一個水果。 | 桃子。
instruction-season | 請說一個季節。 | 春天。
instruction-greeting | 請說一句問候的話。 | 你好。
instruction-bye | 請說一句道別的話。 | 再見。
instruction-count | 請依次說一、二、三。 | 一、二、三。
instruction-water | 用水字說一個詞。 | 河水。
instruction-mountain | 用山字說一個詞。 | 高山。
instruction-question | 請說一句問話。 | 你今天好嗎？
instruction-congrats | 請給我一句祝福。 | 祝你每天平安快樂。
instruction-read | 請用讀書說一句話。 | 我喜歡讀書。
instruction-spring | 請用春天說一句話。 | 春天的花開了。
extract-name | 小明在看書。誰在看書？ | 小明。
extract-thing | 小紅拿著一把傘。小紅拿著什麼？ | 一把傘。
extract-place | 小王在院中澆花。他在哪兒？ | 院中。
extract-color | 桌上有一朵紅花。花是什麼顏色？ | 紅色。
extract-time | 我明天去看朋友。我何時去？ | 明天。
extract-number | 盒中有三支筆。有多少支筆？ | 三支。
extract-person | 姐姐在煮飯，弟弟在讀書。誰在煮飯？ | 姐姐。
extract-action | 小林正在掃地。他在做什麼？ | 掃地。
extract-object | 爺爺在喝茶。他喝的是什麼？ | 茶。
extract-weather | 今天下雨，昨天晴。今天是晴還是雨？ | 下雨。
extract-owner | 這本書是小青的。書是誰的？ | 小青的。
extract-bird | 樹上有兩個鳥巢。鳥巢在哪兒？ | 樹上。
extract-direction | 他向東走。朝哪個方向走？ | 東。
extract-feeling | 小玉收到禮物，很開心。小玉心情如何？ | 很開心。
extract-choice | 桌上有茶和水，我選水。我選了什麼？ | 水。
extract-order | 小花先吃飯，再讀書。先做什麼？ | 吃飯。
fact-sun | 太陽從哪邊升起？ | 東邊。
fact-night | 夜間常能看見什麼？ | 月亮和星星。
fact-fish | 魚通常生活在哪兒？ | 水中。
fact-bird | 鳥用什麼飛？ | 翅膀。
fact-cat | 貓通常有多少條腿？ | 四條腿。
fact-year | 一年有多少個月？ | 十二個月。
fact-season | 一年通常分哪四季？ | 春、夏、秋、冬。
fact-day | 一天有多少個小時？ | 二十四個小時。
fact-hand | 人通常有多少個手掌？ | 兩個手掌。
fact-eye | 人用什麼看東西？ | 眼睛。
fact-ear | 耳朵可以分辨什麼？ | 聲音。
fact-nose | 人用什麼聞香味？ | 鼻子。
fact-wash | 洗手要用什麼？ | 水和肥皂。
fact-book | 書是用來做什麼的？ | 書可以用來閱讀和學習。
fact-pen | 筆是用來做什麼的？ | 筆可以用來寫字。
fact-umbrella | 傘可以用來做什麼？ | 傘可以用來擋雨。
fact-ice | 冰受熱會變成什麼？ | 水。
fact-flower | 花草生長通常需要什麼？ | 水、陽光和養分。
fact-tea | 茶通常是用來喝還是穿的？ | 喝的。
fact-winter | 冬天通常比夏天冷還是熱？ | 冷。
fact-apple | 桃子是水果還是石頭？ | 水果。
fact-wings | 魚和鳥，哪個有翅膀？ | 鳥。
fact-add | 一加一是多少？ | 二。
fact-subtract | 三減一是多少？ | 二。
"""

VALIDATION_SOURCE = """
greeting-hello | 你好啊。 | 你好，有什麼可以幫你？
greeting-morning | 早安。 | 早上好，祝你今天順利。
greeting-chat | 我想找你聊聊天。 | 好啊，你想聊什麼？
greeting-there | 現在有人在嗎？ | 我在，請說。
identity-who | 能介紹一下你自己嗎？ | 我是一個用來學習的小模型。
identity-human | 你是一個人嗎？ | 不是，我是一個文字模型。
identity-error | 我能完全相信你的答案嗎？ | 不一定，重要的事請再核實。
identity-internet | 你可以替我查今天的新消息嗎？ | 我不能查看即時消息。
thanks-help | 謝謝你幫我解答。 | 不用謝，希望能幫到你。
thanks-simple | 多謝了。 | 不用謝。
farewell-bye | 我得走開了，再會。 | 好的，再見。
farewell-night | 我要去睡了，晚安。 | 晚安，早些休息。
weather-rain | 午間會不會下雨？ | 我不知道，請查當地的晴雨消息。
weather-cold | 不知道外面現在是否很冷。 | 我看不到外面，請查看當地消息。
weather-city | 上海明天是晴天嗎？ | 我不知道明天會不會晴，請查當地消息。
weather-umbrella | 我正要出門，是否需要傘？ | 請先查看當地的晴雨消息，再決定是否帶傘。
daily-thirst | 現在覺得口渴了。 | 可以先喝些水。
daily-tired | 忙了一天，有點累了。 | 可以停一會兒，休息一下。
daily-work | 手頭事情很多，從何開始？ | 先列出事情，再挑最要緊的一件。
daily-forget | 如何記住要辦的小事？ | 可以把要辦的事寫下來。
daily-rain | 雨還在下，我正要出去。 | 記得帶傘，小心路滑。
daily-learn | 學新東西覺得吃力，怎樣開始？ | 可以分成小步，一步一步學。
opposite-large | 和大意思相反的字是什麼？ | 小。
opposite-hot | 請說出熱的反義詞。 | 冷。
synonym-happy | 換個詞表達高興。 | 開心。
synonym-help | 換個詞說幫忙。 | 幫助。
instruction-good | 回答只用好這個字。 | 好
instruction-hello | 你的回答只能是你好兩字。 | 你好
extract-name | 小明正在讀書。讀書的是誰？ | 小明。
extract-color | 有一朵花，它是紅色的。花是何色？ | 紅色。
fact-sun | 日出時太陽在哪個方向？ | 東邊。
fact-fish | 魚一般住在什麼地方？ | 水中。
"""

PROBE_SOURCE = """
arithmetic-compose | 三加四再減二是多少？ | 五。
instruction-unseen | 只回答春和秋，中間用頓號分開。 | 春、秋
extract-composed | 小王給小李兩本書，小李給小青一本。誰收到一本書？ | 小青。
negation | 小明沒有拿傘，小紅拿了傘。誰拿了傘？ | 小紅。
sort | 請把三、一、二從小到大排列。 | 一、二、三。
word-transfer | 厚的反義詞是什麼？ | 薄。
unknown-private | 我家桌上現在放著什麼？ | 我看不到你家的桌子，無法知道。
long-writing | 請寫一篇一千字的故事。 | 我還不能寫好長篇故事。
"""


def parse_source(source: str, split: str) -> list[dict[str, object]]:
    """Make the public JSONL contract from explicitly authored pairs."""
    rows: list[dict[str, object]] = []
    for line in source.strip().splitlines():
        key, question, answer = (part.strip() for part in line.split("|"))
        if not all((key, question, answer)):
            raise ValueError(f"{split}: empty key, question, or answer")
        rows.append(
            {
                "id": f"{split}-{key}",
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    return rows


def validate(
    splits: dict[str, list[dict[str, object]]], tokenizer: dict[str, object]
) -> dict[str, dict[str, int]]:
    """Reject unknown characters, duplicate IDs/questions, or excess context.

    This fixture targets the existing character tokenizer. Encoding every Unicode
    character via its actual token ID and appending EOS matches that tokenizer's
    encode(text, add_eos=True); no literal '<eos>' text is placed in an answer.
    """
    if tokenizer.get("type") != "char" or tokenizer.get("format_version") != 1:
        raise ValueError("The short QA fixture requires a v1 character tokenizer")
    tokens = tokenizer["tokens"]
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("Tokenizer tokens must be a list of strings")
    if len(tokens) != len(set(tokens)):
        raise ValueError("Tokenizer contains duplicate tokens")
    token_to_id = {token: index for index, token in enumerate(tokens)}
    specials = tokenizer["special_tokens"]
    if not isinstance(specials, dict) or "eos" not in specials:
        raise ValueError("Tokenizer must define an EOS special token")
    eos_id = token_to_id[specials["eos"]]
    if len(specials["eos"]) <= 1:
        raise ValueError("EOS must be a real special token, not a character")
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    stats: dict[str, dict[str, int]] = {}
    for split, rows in splits.items():
        lengths: list[int] = []
        answer_lengths: list[int] = []
        for row in rows:
            row_id = row["id"]
            messages = row["messages"]
            question = messages[0]["content"]
            answer = messages[1]["content"]
            key = unicodedata.normalize("NFC", question).strip()
            if row_id in seen_ids or key in seen_questions:
                raise ValueError(f"{row_id}: duplicate ID or user question")
            seen_ids.add(row_id)
            seen_questions.add(key)
            rendered = f"問：{question}\n答：{answer}"
            if any(special in rendered for special in specials.values()):
                raise ValueError(f"{row_id}: literal special token in conversation")
            unknown = sorted(set(rendered) - token_to_id.keys())
            if unknown:
                raise ValueError(f"{row_id}: unknown characters {unknown!r}")
            ids = [token_to_id[char] for char in rendered] + [eos_id]
            input_length = len(ids) - 1  # Shift inputs/targets once for next token.
            if input_length > CONTEXT_LENGTH:
                raise ValueError(f"{row_id}: input length {input_length} exceeds 64")
            lengths.append(input_length)
            answer_lengths.append(len(answer) + 1)  # Includes supervised EOS.
        stats[split] = {
            "examples": len(rows),
            "max_input_tokens": max(lengths),
            "max_answer_tokens_with_eos": max(answer_lengths),
            "unknown_characters": 0,
        }
    return stats


def readme(stats: dict[str, dict[str, int]], tokenizer_sha256: str) -> str:
    table = "\n".join(
        f"| `{name}.jsonl` | {values['examples']} | "
        f"{values['max_input_tokens']} | "
        f"{values['max_answer_tokens_with_eos']} | 0 |"
        for name, values in stats.items()
    )
    return f"""# Short QA fixture

这是一份在本次开发中由开发助手直接编写的合成短问答，不是采集的真人对话。
未调用外部生成 API、抓取资料或以待微调模型的输出作为答案标签。
原始问答保存在 `scripts/prepare_short_qa.py`，
与仓库一起采用 MIT 许可（见根目录 `LICENSE`）。

## 数据与边界

- `train.jsonl`：问候、身份和限制、感谢道别、缺少实时天气信息时的回答、
  简单日常建议、近反义词、短指令、上下文内提取和极简单常识。
- `validation.jsonl`：固定划分的未见问法；允许与训练集复用意图和参考答案。
  这是窄域改写泛化检查，不能据此判断知识、通用推理或开放对话能力。
- `probes.jsonl`：组合算术、未见指令、关系提取、否定、排序、新反义词、
  私人未知信息和长篇写作要求；含参考答案，仅用于展示能力边界。
  不参与训练或选取检查点；也不应在看过输出后修改本轮数据来追逐分数。
- 不做随机切分。三个文件的问题与 ID 均不重复；相近问法是有意保留的。
  回答很短，不能用于训练多轮记忆或长回复。

每行格式为 `{{"id":"...","messages":[{{"role":"user","content":"..."}},
{{"role":"assistant","content":"..."}}]}}`。正文使用现有词表能表达的繁体中文；
没有自动繁简转换、未知字替换、截断或静默丢弃样本。

## 模板与上下文

训练和推理统一采用 `問：{{question}}\\n答：{{answer}}`，不增加 BOS。
编码完整文本后追加 tokenizer 的真实 EOS ID（不是六个字符 `<eos>`）。
将序列移位一次得到输入与目标，只监督回答及其 EOS。
下表的输入长度为 `len(完整文本 token IDs + EOS) - 1`，均不超过 64。

| 文件 | 条数 | 最长输入 token | 最长回答 token（含 EOS） | 未知字数 |
| --- | ---: | ---: | ---: | ---: |
{table}

## 复现与校验

从仓库根目录运行：

```sh
python scripts/prepare_short_qa.py
python scripts/prepare_short_qa.py --check
```

默认使用 `artifacts/live-runs/run-7b2cf310a73a/tokenizer.json`。
可用 `--tokenizer PATH --output PATH` 指定其他路径；必须为 v1 字符 tokenizer。
生成前严格检查所有模板/问答字符的词表覆盖、EOS、重复 ID/问题和序列长度。
`--check` 仅比较生成内容与现有文件，发现差异即失败。

本次校验 tokenizer SHA-256：`{tokenizer_sha256}`。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tokenizer_bytes = args.tokenizer.read_bytes()
    tokenizer = json.loads(tokenizer_bytes)
    splits = {
        "train": parse_source(TRAIN_SOURCE, "train"),
        "validation": parse_source(VALIDATION_SOURCE, "validation"),
        "probes": parse_source(PROBE_SOURCE, "probes"),
    }
    stats = validate(splits, tokenizer)
    documents = {
        f"{split}.jsonl": "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        )
        for split, rows in splits.items()
    }
    documents["README.md"] = readme(stats, hashlib.sha256(tokenizer_bytes).hexdigest())
    if args.check:
        for name, expected in documents.items():
            path = args.output / name
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise ValueError(f"Generated content differs from {path}")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, content in documents.items():
            (args.output / name).write_text(content, encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
