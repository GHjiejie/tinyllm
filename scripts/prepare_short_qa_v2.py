"""Reproduce contrastive, vocabulary-safe short QA data without model output.

All facts and dialogue targets are authored by the development assistant here.
Arithmetic and explicit-context answers are derived by deterministic rules.
No network or generation API is used.
The sealed evaluation set is maintained separately and is never read here.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from tinyllm.sft_data import (
    encode_conversations,
    read_conversations,
    validate_disjoint_splits,
)
from tinyllm.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = ROOT / "artifacts/live-runs/run-7b2cf310a73a/tokenizer.json"
DEFAULT_OUTPUT = ROOT / "data/short-qa-v2"
CONTEXT_LENGTH = 64
SEED = 20261018
NUMBERS = tuple("零一二三四五六七八九") + ("十",)
NAMES = ("小明", "小紅", "小青", "小林", "小王", "小李", "小玉", "小花")
ACTIONS = ("讀書", "寫字", "喝水", "吃飯", "掃地", "澆花", "唱歌", "畫畫")
THINGS = ("書", "筆", "傘", "茶", "水", "花", "桃子", "石頭")
PLACES = ("屋中", "院中", "樹下", "門口", "河邊", "山上", "桌旁", "窗前")

# Five authored questions per intent; answers are deliberately short and distinct.
# Consecutive entries contrast easily confused requests.
CONVERSATIONS = """
你好。|你好呀。|你好啊。|朋友，你好。|向你問好。=>你好。
早上好。|早安。|清晨好。|早晨見面怎麼問候？|早上見面說什麼？=>早上好。
晚上好。|晚間好。|夜晚見面怎麼問候？|晚上見面說什麼？|向你說聲晚上好。=>晚上好。
中午好。|午間好。|中午見面說什麼？|午間見面怎麼問候？|向你說聲中午好。=>中午好。
晚安。|我要睡覺了。|我准備睡了。|睡前道別說什麼？|我要去睡了。=>晚安。
謝謝。|謝謝你。|多謝了。|多謝你的幫忙。|謝謝你回答我。=>不用謝。
再見。|下次再聊。|我要走了。|我先告辭了。|我們下回再聊吧。=>再見。
明天見。|明天再聊。|我們明日再見。|明天再說吧。|明日再會。=>明天見。
你在嗎？|現在能說話嗎？|你還在嗎？|可以聊聊嗎？|我能問問題嗎？=>我在，請說。
你是誰？|你叫什麼？|該怎麼稱呼你？|你是什麼模型？|請介紹你自己。=>我是小模型。
你是真人嗎？|你是人嗎？|你是個人嗎？|你有人的身子嗎？|你是不是人？=>不是，我是文字模型。
你會答錯嗎？|你的回答一定對嗎？|你每次都答對嗎？|你可能弄錯嗎？|能完全相信你的答案嗎？=>我會答錯，請核實。
我口渴了。|我有點渴，怎麼辦？|口渴該做什麼？|我想解渴。|嘴巴很乾，想喝點東西。=>喝些水。
我累了。|做事累了怎麼辦？|我有些疲倦。|忙了一天很累。|身子疲倦想歇會兒。=>休息一下。
我餓了。|肚子餓了怎麼辦？|我想吃點東西。|我還沒吃飯，很餓。|我有些肚子餓。=>吃些飯。
我困了。|我想睡覺。|我很困，該怎麼辦？|眼睛都快睜不開了。|困得想睡了。=>早些睡覺。
我冷了。|天冷該怎麼辦？|我覺得有些冷。|衣服太少，身上冷。|冷得想加衣。=>加件衣服。
桌子很亂怎麼辦？|書桌太亂了。|桌上東西很亂。|我想收拾桌子。|桌子亂了該做什麼？=>整理桌子。
屋子很亂怎麼辦？|房間太亂了。|屋中東西很亂。|我想收拾屋子。|房間亂了該做什麼？=>整理房間。
杯子用完了怎麼辦？|喝完水要怎麼收杯子？|用過的杯子要怎樣？|杯子髒了。|我想把杯子弄乾淨。=>把杯子洗乾淨。
手髒了怎麼辦？|手上有灰，怎麼辦？|吃飯前要做什麼？|飯前該洗什麼？|我想把手弄乾淨。=>把手洗乾淨。
外面下雨，我要出門。|下雨出門要帶什麼？|雨天外出該帶什麼？|正在下雨，帶什麼擋雨？|要出門了，外頭有雨。=>記得帶傘。
我忘了要做的事。|如何記住要辦的事？|我常忘記事情。|怕忘記事情怎麼辦？|要辦的事情記不住。=>把事情寫下來。
事情太多先做什麼？|好多事情怎麼安排？|忙得不知從何開始。|有好多工作要做。|事情多得做不完怎麼辦？=>先做最要緊的事。
新東西太難學了。|學習很難怎麼辦？|學新東西應怎樣開始？|我想學東西卻覺得難。|我學得很慢怎麼辦？=>分成小步慢慢學。
我想向朋友道謝。|別人幫了我，說什麼？|受人幫助應該說什麼？|朋友幫忙后怎麼說？|得到幫助如何道謝？=>謝謝你。
我不小心碰到別人。|撞到人該說什麼？|碰到了朋友怎麼認錯？|做錯事怎麼認錯？|我想向別人認錯。=>對不起。
朋友向我認錯。|別人說對不起，我怎麼答？|朋友不小心碰到我并認錯。|對方認錯了，怎麼回？|別人認錯時可以說什麼？=>不要緊。
朋友來家里了。|有人來做客怎麼招呼？|我想歡迎朋友。|朋友來訪該怎麼說？|客人進門時說什麼？=>歡迎，請進。
借的書看完了。|看完借來的書怎麼辦？|借來的書該還了。|朋友的書我讀完了。|借書用完后要做什麼？=>把書還給對方。
旁邊有人讀書。|別人讀書時該怎樣？|屋里有人看書，能大聲說話嗎？|旁人學習時怎麼做？|我怕打扰讀書的人。=>小聲說話。
出門前要關好什麼？|要离家了，門窗怎麼辦？|出門前門窗該如何？|我准備出門，門要怎樣？|离家時要檢查什麼？=>關好門窗。
你知道我桌上有什麼嗎？|我家里現在有誰？|你能看見我嗎？|你看得到我的房間嗎？|我的書放在哪里？=>我看不到，無法知道。
今天會下雨嗎？|明天會晴嗎？|現在外面冷不冷？|今晚會起風嗎？|北京今天有雨嗎？=>請查當地的晴雨消息。
你能查即時消息嗎？|你能上网查消息嗎？|你知道今天的新消息嗎？|能幫我查當前消息嗎？|你能查今天的事嗎？=>我不能查即時消息。
你什麼都知道嗎？|你知道所有事情嗎？|天下的事你都懂嗎？|你全都能回答嗎？|你有不知道的事嗎？=>我知道的很少。
你能寫長篇故事嗎？|請寫一千字的故事。|你擅長寫長文章嗎？|寫一篇很長的文章吧。|你能寫很多頁的文章嗎？=>我還不會寫長篇文章。
讀書要大聲還是安靜？|在書房怎樣不打扰人？|大家讀書時要如何？|在書房讀書要保持怎樣的環境？|讀書時如何少打扰別人？=>保持安靜。
想借書該怎麼問？|向朋友借書如何開口？|我想借這本書，怎麼說？|借別人的書要怎麼說？|我想問人借一本書。=>請問能借我這本書嗎？
問路前先說什麼？|向人問路怎麼開口？|我想禮貌地問路。|找人問路應先說什麼？|請人指路時先怎麼說？=>您好，請問。
我說錯了，對不起。|對不起，我弄錯了。|對不起，剛才說錯了。|我把話說錯了。|不好意思，我答錯了。=>不要緊，可以再說。
我把事情做完了。|今天的工作都做好了。|我已完成今天的事。|忙完了可以歇會兒嗎？|事情全做完了。=>辛苦了，休息一下。
我想練字。|怎樣練習寫字？|我希望字寫得好。|想把字寫好怎麼辦？|寫字不好如何練？=>每天認真寫一些字。
我想每天讀書。|怎樣開始每天讀書？|我想養成讀書習慣。|每天看書從哪開始？|我想堅持看書。=>每天先讀一小段。
朋友還沒到，我著急。|等朋友時很著急怎麼辦？|朋友來晚了怎麼辦？|我在等人，有些急。|等的人遲遲沒來。=>先問問朋友，再耐心等。
我的筆不見了。|找不到筆怎麼辦？|我想找自己的筆。|筆不知道放哪了。|剛才的筆找不到了。=>先找常放筆的地方。
出門怕忘帶東西。|怎樣記得帶齊東西？|我常忘帶東西。|出門前要如何准備？|帶東西總記不全。=>寫張清單再檢查。
我想找地方讀書。|哪里适合安靜讀書？|讀書該找怎樣的地方？|我想安靜地看書。|看書時想少受打扰。=>找個安靜的地方。
學習時總想玩。|讀書總分心怎麼辦？|我看書時想做別的事。|學習時東西太多會分心。|我讀書不能專心。=>先收起無關的東西。
我做錯了小事。|犯了小錯怎麼辦？|我把一件小事弄錯了。|有件小事沒做好。|做錯事后該先做什麼？=>先想辦法補救。
"""

ANTONYMS = """
大 小
熱 冷
上 下
快 慢
長 短
多 少
明 暗
內 外
高 低
遠 近
厚 薄
深 淺
前 后
左 右
開 關
進 退
早 晚
新 舊
好 坏
真 假
有 無
來 去
生 死
強 弱
重 輕
黑 白
正 反
輸 贏
升 降
增 減
"""
SYNONYMS = """
高興 開心
美麗 好看
觀看 看
幫忙 幫助
微小 細小
迅速 快速
傷心 難過
常常 經常
歡喜 高興
馬上 立刻
安靜 清靜
明白 清楚
朋友 友人
快樂 高興
回來 歸來
回答 答覆
聰明 伶俐
疲倦 勞累
乾淨 清洁
害怕 恐懼
"""

# Each fact includes five natural independently authored formulations.
FACTS = """
東邊。|太陽從哪邊升起？|太陽在哪邊升起？|日出在什麼方向？|早上太陽從哪方出來？|太陽升起的方向是什麼？
西邊。|太陽從哪邊落下？|太陽在哪邊落下？|日落在什麼方向？|傍晚太陽向哪方落下？|太陽落下的方向是什麼？
水中。|魚通常住在哪里？|魚生活在哪里？|魚一般在哪兒生活？|魚通常在什麼地方游？|魚游動的地方是哪里？
翅膀。|鳥用什麼飛？|鳥靠什麼飛行？|鳥飛行要用什麼？|鳥身上什麼能幫它飛？|鳥飛起來靠的是什麼？
四條腿。|貓通常有多少條腿？|一只貓一般有多少條腿？|貓的腿通常有多少條？|貓一般長著多少條腿？|通常貓有多少條腿？
四條腿。|狗通常有多少條腿？|一只狗一般有多少條腿？|狗的腿通常有多少條？|狗一般長著多少條腿？|通常狗有多少條腿？
兩條腿。|人通常有多少條腿？|一個人一般有多少條腿？|人的腿通常有多少條？|人一般長著多少條腿？|通常人有多少條腿？
十二個月。|一年有多少個月？|一年共有多少個月？|一整年是多少個月？|多少個月是一年？|一年的月份共有多少？
二十四個小時。|一天有多少個小時？|一天共有多少個小時？|一整天是多少個小時？|多少個小時是一天？|一天的時間有多少個小時？
七天。|一個星期有多少天？|每個星期共有多少天？|一周有多少天？|一星期是多少天？|一個星期總共有多少天？
眼睛。|人用什麼看東西？|看東西要用什麼？|身上什麼能看東西？|人看書時用什麼看？|我們靠什麼看到東西？
耳朵。|人用什麼听聲音？|听聲音要用什麼？|身上什麼能听聲音？|人听歌時用什麼听？|我們靠什麼听到聲音？
鼻子。|人用什麼聞味道？|聞香味要用什麼？|身上什麼能聞味道？|人聞花香時用什麼？|我們靠什麼聞到香味？
嘴巴。|人用什麼吃東西？|吃飯要用什麼部位？|身上什麼能吃東西？|人說話吃飯用什麼？|我們用什麼把飯吃下？
水。|冰受熱會變成什麼？|冰化了是什麼？|冰融化后變成什麼？|冰變熱化開是什麼？|冰塊化開后是什麼？
冰。|水結冰后變成什麼？|水冷到結冰成了什麼？|結冰的水叫什麼？|水凍住后成了什麼？|水被凍成了什麼？
水和肥皂。|洗手可以用什麼？|要把手洗乾淨用什麼？|用什麼洗手比較乾淨？|洗髒手可用哪些東西？|髒了的手用什麼洗？
寫字。|筆可以用來做什麼？|筆有什麼用途？|人拿筆通常做什麼？|筆是用來干什麼的？|用筆能做什麼事？
閱讀。|書可以用來做什麼？|書有什麼用途？|人拿書通常做什麼？|書是用來干什麼的？|拿到一本書可以做什麼？
擋雨。|傘可以用來做什麼？|雨傘有什麼用途？|下雨時撐傘做什麼？|雨傘是用來干什麼的？|雨天用傘能做什麼？
照明。|燈可以用來做什麼？|燈有什麼用途？|天黑開燈是為了什麼？|燈是用來干什麼的？|黑夜里燈能幫人做什麼？
剪東西。|剪刀可以用來做什麼？|剪刀有什麼用途？|拿剪刀通常做什麼？|剪刀是用來干什麼的？|剪刀能幫人做什麼？
喝水。|杯子可以用來做什麼？|杯子有什麼用途？|人拿水杯通常做什麼？|水杯是用來干什麼的？|用水杯能做什麼事？
開門。|門上的鑰匙能做什麼？|鑰匙有什麼用途？|開門的鑰匙用來做什麼？|門鑰匙是用來干什麼的？|用鑰匙可以把門怎樣？
水果。|桃子是什麼食物？|桃子是水果還是石頭？|桃子屬于什麼食物？|桃子是哪一類食物？|桃是蔬菜還是水果？
水果。|梨是什麼食物？|梨是水果還是石頭？|梨屬于什麼食物？|梨是哪一類食物？|梨是蔬菜還是水果？
水果。|石榴是什麼食物？|石榴是水果還是石頭？|石榴屬于什麼食物？|石榴是哪一類食物？|石榴是蔬菜還是水果？
喝的。|茶是喝的還是穿的？|茶是拿來喝還是穿？|茶用來喝還是寫字？|茶通常是喝的嗎？|茶是用來喝的東西嗎？
冷。|冬天通常比夏天冷還是熱？|冬天和夏天相比通常怎樣？|冬季一般比夏季冷嗎？|冬天相對夏天通常冷嗎？|冬日一般比夏日冷還是熱？
熱。|夏天通常比冬天冷還是熱？|夏天和冬天相比通常怎樣？|夏季一般比冬季熱嗎？|夏天相對冬天通常熱嗎？|夏日一般比冬日冷還是熱？
鳥。|魚和鳥哪個有翅膀？|魚和鳥誰有翅膀？|有翅膀的是魚還是鳥？|鳥和魚之中哪個會飛？|魚和鳥哪個靠翅膀飛？
魚。|魚和鳥哪個在水里游？|魚和鳥誰通常在水中游？|在水里游的是魚還是鳥？|鳥和魚之中哪個用尾巴游動？|魚和鳥哪個用尾巴游？
春天。|冬天之后是哪個季節？|冬季過后是什麼季節？|冬天過去后到了哪一季？|接在冬天后面的是哪一季？|冬天結束后哪個季節來了？
夏天。|春天之后是哪個季節？|春季過后是什麼季節？|春天過去后到了哪一季？|接在春天后面的是哪一季？|春天結束后哪個季節來了？
秋天。|夏天之后是哪個季節？|夏季過后是什麼季節？|夏天過去后到了哪一季？|接在夏天后面的是哪一季？|夏天結束后哪個季節來了？
冬天。|秋天之后是哪個季節？|秋季過后是什麼季節？|秋天過去后到了哪一季？|接在秋天后面的是哪一季？|秋天結束后哪個季節來了？
太陽。|白天主要是什麼照亮大地？|白天陽光來自什麼？|地上的陽光從哪里來？|天上什麼發出陽光？|白日里什麼帶來陽光？
月亮。|夜空的什麼帶來月光？|天上的什麼帶來月光？|月光是從什麼來的？|夜里說的月光屬于什麼？|月光中的月指什麼？
紅色。|紅花是什麼顏色？|紅花的顏色是什麼？|一朵紅花是何色？|紅色花朵的顏色叫什麼？|紅花是白色還是紅色？
白色。|白紙是什麼顏色？|白紙的顏色是什麼？|一張白紙是何色？|白色紙張的顏色叫什麼？|白紙是黑色還是白色？
"""

COPY_WORDS = tuple(
    [
        "好",
        "是",
        "不是",
        "謝謝",
        "你好",
        "再見",
        "春風",
        "月光",
        "紅色",
        "河水",
        "高山",
        "讀書",
        "春天",
        "夏天",
        "秋天",
        "冬天",
        "天空",
        "白云",
        "太陽",
        "月亮",
        "星星",
        "東",
        "西",
        "南",
        "北",
        "上",
        "下",
        "左",
        "右",
        "前",
        "后",
        "水",
        "火",
        "山",
        "河",
        "花",
        "草",
        "樹",
        "葉",
        "書",
        "筆",
        "紙",
        "桌",
        "椅",
        "門",
        "窗",
        "茶",
        "飯",
        "貓",
        "狗",
        "魚",
        "鳥",
        "小明",
        "小紅",
        "小青",
        "小林",
        "小王",
        "小李",
        "小玉",
        "小花",
        "平安",
        "快樂",
        "安靜",
        "開心",
        "清晨",
        "夜晚",
        "朋友",
        "家人",
        "院子",
        "房間",
        "寫字",
        "喝水",
        "吃飯",
        "掃地",
        "澆花",
        "唱歌",
        "畫畫",
        "一二三",
        "三二一",
        "春夏秋冬",
        "紅花白云",
    ]
)


def record(sample_id: str, question: str, answer: str) -> dict[str, Any]:
    return {
        "id": sample_id,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def build_splits() -> dict[str, list[dict[str, Any]]]:
    train: dict[str, list[tuple[str, str]]] = {}
    validation: dict[str, list[tuple[str, str]]] = {}

    def add(category: str, question: str, answer: str, *, dev: bool = False) -> None:
        target = validation if dev else train
        target.setdefault(category, []).append((question, answer))

    for line in CONVERSATIONS.strip().splitlines():
        questions, answer = line.split("=>")
        for question in questions.split("|"):
            add("conversation", question, answer)
        add(
            "conversation", "請回應這句話：" + questions.split("|")[0], answer, dev=True
        )

    for category, source, relation in [
        ("words", ANTONYMS, "反義詞"),
        ("words", SYNONYMS, "近義詞"),
    ]:
        for line in source.strip().splitlines():
            left, right = line.split()
            pairs = (
                [(left, right), (right, left)]
                if relation == "反義詞"
                else [(left, right)]
            )
            for word, answer in pairs:
                if relation == "反義詞":
                    questions = [
                        f"{word}的反義詞是什麼？",
                        f"和{word}意思相反的字是什麼？",
                        f"請說出{word}的反義詞。",
                        f"和{word}相反的是什麼字？",
                        f"{word}的相反意思用哪個字說？",
                    ]
                    dev = f"找一個和{word}意思相反的字。"
                else:
                    questions = [
                        f"{word}的近義詞是什麼？",
                        f"換個詞表達{word}。",
                        f"請說出{word}的近義詞。",
                        f"{word}可以換成什麼詞？",
                        f"和{word}意思相近的是什麼詞？",
                    ]
                    dev = f"找一個和{word}意思相近的詞。"
                for question in questions:
                    add(category, question, answer + "。")
                add(category, dev, answer + "。", dev=True)

    for line in FACTS.strip().splitlines():
        answer, *questions = line.split("|")
        for question in questions:
            add("facts", question, answer)
        add("facts", "請回答：" + questions[0], answer, dev=True)

    for word in COPY_WORDS:
        for question in [
            f"只回答{word}，不加其他字。",
            f"請照著寫：{word}",
            f"把{word}再寫一遍。",
            f"請只說{word}。",
            f"回答只能用{word}。",
        ]:
            add("copy", question, word)
        add("copy", f"請將這些字原樣寫出：{word}", word, dev=True)
    for left, right in itertools.islice(itertools.permutations(COPY_WORDS[:30], 2), 60):
        add("copy", f"只回答{left}和{right}，中間用頓號分開。", left + "、" + right)

    for i, name in enumerate(NAMES):
        for j, action in enumerate(ACTIONS):
            held = (i + j) % 7 == 0
            questions = [
                f"{name}正在{action}。誰在{action}？",
                f"{name}在{action}。做這件事的是誰？",
                f"正在{action}的人叫{name}。那人叫什麼？",
            ]
            for question in questions:
                add("extract", question, name + "。", dev=held)
            for question in [
                f"{name}正在{action}。{name}在做什麼？",
                f"{name}在{action}。他正在做什麼？",
            ]:
                add("extract", question, action + "。", dev=held)
        for j, thing in enumerate(THINGS):
            held = (i + j) % 7 == 0
            add(
                "extract",
                f"{name}拿著{thing}。{name}拿著什麼？",
                thing + "。",
                dev=held,
            )
            add(
                "extract",
                f"{thing}是{name}的。這是誰的{thing}？",
                name + "的。",
                dev=held,
            )
        for j, place in enumerate(PLACES):
            held = (i + j) % 7 == 0
            add(
                "extract",
                f"{name}在{place}讀書。{name}在哪里？",
                place + "。",
                dev=held,
            )
            add("extract", f"{name}在{place}。誰在{place}？", name + "。", dev=held)

    for a in range(11):
        for b in range(11):
            x, y = NUMBERS[a], NUMBERS[b]
            if a + b <= 10:
                answer = NUMBERS[a + b] + "。"
                for question in [
                    f"{x}加{y}是多少？",
                    f"{x}加上{y}等于多少？",
                    f"算一算：{x}加{y}。",
                ]:
                    add("arithmetic", question, answer)
                add("arithmetic", f"請計算{x}和{y}的和。", answer, dev=True)
            if a >= b:
                answer = NUMBERS[a - b] + "。"
                for question in [
                    f"{x}減{y}是多少？",
                    f"{x}減去{y}等于多少？",
                    f"算一算：{x}減{y}。",
                ]:
                    add("arithmetic", question, answer)
                add("arithmetic", f"請計算{x}減{y}的結果。", answer, dev=True)
    # Every intermediate and final result stays within zero to ten.
    combinations = [
        (a, b, c)
        for a in range(1, 7)
        for b in range(1, 5)
        for c in range(1, 5)
        if a + b <= 10 and c <= a + b
    ]
    random.Random(SEED).shuffle(combinations)
    for a, b, c in combinations[:120]:
        question = f"{NUMBERS[a]}加{NUMBERS[b]}再減{NUMBERS[c]}是多少？"
        add("arithmetic", question, NUMBERS[a + b - c] + "。")

    for i, first in enumerate(ACTIONS):
        for j, second in enumerate(ACTIONS):
            if first == second:
                continue
            held = (i + j) % 7 == 0
            add("logic", f"先{first}，再{second}。先做什麼？", first + "。", dev=held)
            add("logic", f"先{first}，再{second}。后做什麼？", second + "。", dev=held)
            add("logic", f"{first}之后{second}。哪件事在前？", first + "。", dev=held)
            add("logic", f"{first}之后{second}。哪件事在后？", second + "。", dev=held)
    for numbers in itertools.permutations(range(1, 6), 3):
        values = "、".join(NUMBERS[number] for number in numbers)
        add(
            "logic",
            f"請把{values}從小到大排列。",
            "、".join(NUMBERS[number] for number in sorted(numbers)) + "。",
        )
        add(
            "logic",
            f"請把{values}從大到小排列。",
            "、".join(NUMBERS[number] for number in sorted(numbers, reverse=True))
            + "。",
        )
    for i, left in enumerate(NAMES):
        for j, right in enumerate(NAMES):
            if left == right:
                continue
            action = ACTIONS[(i + j) % len(ACTIONS)]
            held = (i + j) % 7 == 0
            add(
                "negation",
                f"{left}沒有{action}，{right}在{action}。誰在{action}？",
                right + "。",
                dev=held,
            )
            add(
                "negation",
                f"{left}在{action}，{right}沒有{action}。誰在{action}？",
                left + "。",
                dev=held,
            )
            add(
                "negation",
                f"{left}沒有{action}，{right}在{action}。誰沒有{action}？",
                left + "。",
                dev=held,
            )
            add(
                "negation",
                f"{left}在{action}，{right}沒有{action}。誰沒有{action}？",
                right + "。",
                dev=held,
            )
            thing = THINGS[(i * 3 + j) % len(THINGS)]
            add(
                "negation",
                f"{left}沒拿{thing}，{right}拿了{thing}。誰拿了{thing}？",
                right + "。",
                dev=held,
            )
            add(
                "negation",
                f"{left}拿了{thing}，{right}沒拿{thing}。誰沒拿{thing}？",
                right + "。",
                dev=held,
            )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for split, categories in [("train", train), ("validation", validation)]:
        for category, pairs in categories.items():
            # Development sampling is deterministic, stratified by category and
            # independent of all model output. Test data is never opened.
            if split == "validation":
                pairs = list(pairs)
                random.Random(f"{SEED}-{category}").shuffle(pairs)
                pairs = pairs[:25]
            for index, (question, answer) in enumerate(pairs):
                splits[split].append(
                    record(f"{split}-{category}-{index:04d}", question, answer)
                )
        random.Random(SEED).shuffle(splits[split])
    return splits


def normalized_question(question: str) -> str:
    """Match the training split contract, including Unicode width and spacing."""
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def remove_reserved_questions(
    splits: dict[str, list[dict[str, Any]]], paths: list[Path]
) -> dict[str, int]:
    """Exclude exact questions from explicitly supplied, frozen reserved files.

    Only user questions affect filtering; reserved answers never become training
    labels. This function has no default test path and is not called without an
    explicit --reserved-file argument.
    """
    reserved = {
        normalized_question(row["messages"][0]["content"])
        for path in paths
        for row in read_conversations(path)
    }
    removed = {}
    for split, rows in splits.items():
        retained = [
            row
            for row in rows
            if normalized_question(row["messages"][0]["content"]) not in reserved
        ]
        removed[split] = len(rows) - len(retained)
        splits[split] = retained
    return removed


def validate(
    splits: dict[str, list[dict[str, Any]]], tokenizer_path: Path
) -> dict[str, Any]:
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.to_dict().get("type") != "char":
        raise ValueError("This fixture requires the existing character tokenizer")
    validate_disjoint_splits(splits["train"], splits["validation"])
    seen_questions: set[str] = set()
    vocabulary = set(tokenizer.to_dict()["tokens"])
    stats = {}
    for split, rows in splits.items():
        # The training interface performs the actual EOS/UNK/length validation.
        encoded = encode_conversations(rows, tokenizer, CONTEXT_LENGTH)
        for row in rows:
            question = row["messages"][0]["content"]
            key = normalized_question(question)
            if key in seen_questions:
                raise ValueError(f"Duplicate normalized question: {question}")
            seen_questions.add(key)
            for message in row["messages"]:
                text = message["content"]
                unknown = sorted(set(text) - vocabulary)
                if unknown:
                    raise ValueError(f"{row['id']}: unknown characters {unknown!r}")
        stats[split] = {
            "examples": len(rows),
            "max_input_tokens": max(len(item.input_ids) for item in encoded),
            "max_answer_tokens_with_eos": max(len(item.answer) + 1 for item in encoded),
            "unknown_characters": 0,
            "categories": dict(
                sorted(Counter(row["id"].split("-")[1] for row in rows).items())
            ),
        }
    return stats


def readme(stats: dict[str, Any], tokenizer_hash: str) -> str:
    rows = "\n".join(
        f"| `{split}.jsonl` | {value['examples']} | "
        f"{value['max_input_tokens']} | {value['max_answer_tokens_with_eos']} | 0 |"
        for split, value in stats.items()
    )
    categories = "\n".join(
        f"| {category} | {count} | {stats['validation']['categories'][category]} |"
        for category, count in stats["train"]["categories"].items()
    )
    return f"""# Short QA v2: contrastive short answers

本数据由开发助手编写的合成规则可复现生成，源规则位于
`scripts/prepare_short_qa_v2.py`，遵循仓库 MIT 许可。
没有下载外部数据，没有调用生成 API，也不以待训练模型的输出作为答案标签。
沿用现有混合简繁字符词表、64 token 上下文和单轮问答模板。
源规则直接选用词表内字形；未做运行时繁简转换。

这轮重点是让回答依赖问题：早晚问候、渴与累、升起与落下、近义与反义、
加与减、先与后、肯定与否定均有对照；姓名、物品、动作和位置可交换。
标准回答以一到十二字为主，只回答问题需要的内容，避免长客套话。
原始 `data/short-qa` 数据保持原样。旧版 32 条验证和 8 条 probes 已用于诊断，
不能再宣称它们是新盲测。本生成器不会读取独立测试文件或任何模型输出。

## 划分和边界

- `train.jsonl`：固定规则的训练集。近似问法和相同答案有意保留，使相同意图绑定一致答案。
- `validation.jsonl`：每类固定抽取 25 条，供调参、选 checkpoint；不属于最终盲测。
  对话、常识、词义和复制使用单独问法；上下文提取、先后和否定按实体/动作组合保留，
  训练与开发验证没有相同的标准化问题。算术以未训练问法检验已覆盖的运算。
- 这是小模型的窄域短答课程，不是通用对话或开放推理数据。
  开发验证可与训练复用答案和事实，因而只说明改写或组合的泛化。
- 算术覆盖零至十范围内的加减，组合题每步不超出该范围；不涉及负数。
  复制指令严格保持原文且不添标点；其他短答案通常以句号结束。

类别由 ID 的第二段标记（如 `train-arithmetic-0000`），JSONL 仍严格只有
`id` 与 `messages`；类别统计如下。

| 类别 | 训练 | 开发验证 |
| --- | ---: | ---: |
{categories}

## 模板与检查

训练和推理统一使用 `問：{{question}}\\n答：{{answer}}`，追加真实 EOS token。
调用 `tinyllm.sft_data.encode_conversations` 严格检查：未知字直接报错，
不转换繁简、不替换或丢弃字符、不截断序列；只监督答案及其 EOS。
跨划分使用 `validate_disjoint_splits` 校验，所有问题再次做 NFKC 去重。

| 文件 | 条数 | 最长移位输入 token | 最长回答 token（含 EOS） | UNK |
| --- | ---: | ---: | ---: | ---: |
{rows}

```sh
python scripts/prepare_short_qa_v2.py
python scripts/prepare_short_qa_v2.py --check
```

可通过 `--tokenizer PATH --output PATH` 选择路径；默认词表为
`artifacts/live-runs/run-7b2cf310a73a/tokenizer.json`。
`--reserved-file PATH` 可重复传入：生成前只按用户问题的 NFKC、casefold 和空白压缩
结果排除精确重合记录，并打印 train/validation 各移除多少条。无默认测试路径，
生成器开发阶段未读取独立测试。若使用此选项，复现和 `--check` 时也传入相同文件。
`--check` 对生成结果逐字比较，任何变化均失败。固定 seed 为 {SEED}。
词表 SHA-256：`{tokenizer_hash}`。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reserved-file", type=Path, action="append", default=[])
    args = parser.parse_args()
    splits = build_splits()
    removed = remove_reserved_questions(splits, args.reserved_file)
    if args.reserved_file:
        print(json.dumps({"reserved_questions_removed": removed}, ensure_ascii=False))
    stats = validate(splits, args.tokenizer)
    documents = {
        f"{split}.jsonl": "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        )
        for split, rows in splits.items()
    }
    documents["README.md"] = readme(
        stats, hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    )
    if args.check:
        for name, content in documents.items():
            path = args.output / name
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Generated content differs from {path}")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, content in documents.items():
            (args.output / name).write_text(content, encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
