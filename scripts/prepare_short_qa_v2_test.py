"""Reproduce the independently authored, frozen final short-QA test.

This module intentionally does not import any training data generator or inspect
the v2 train/validation sets. Legacy questions are loaded solely into a set to
reject exact overlap. Never edit this set in response to model predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/short-qa-v2"
TOKENIZER = ROOT / "artifacts/live-runs/run-7b2cf310a73a/tokenizer.json"
FROZEN_AT = "2026-10-18T02:34:10+08:00"
TEMPLATE_VERSION = "tinyllm-short-qa-v1"

# Every row is category, question, canonical answer, accepted alternative answers.
# These questions were authored without reading v2 training/development data.
GROUPS = {
    "greeting_politeness_identity": [
        ("我剛起床，向你道早安。", "早安。", ["早安", "你早", "早上好", "早上好。"]),
        ("今晚睡前，我向你說晚安。", "晚安。", ["晚安", "祝你好夢", "祝你好夢。"]),
        (
            "客人對你說謝謝，你可怎樣回應？",
            "不客气。",
            ["不用謝。", "不用謝", "不客气"],
        ),
        ("我向你道別，說下回再聊。", "再見。", ["再見", "下回再聊。", "下回再聊"]),
        (
            "我不小心打扰你，向你說對不起。",
            "沒關系。",
            ["沒關系", "不要緊。", "不要緊"],
        ),
        ("請問，你是人還是模型？", "模型。", ["模型", "我是模型。", "我是模型"]),
        ("你和我交談時，是用文字嗎？", "是。", ["是", "是的。", "是的"]),
        ("你有人的身体嗎？", "沒有。", ["沒有", "我沒有。", "我沒有"]),
        ("我說你好，請你也向我問好。", "你好。", ["你好", "您好。", "您好"]),
        (
            "今天第一次見面，請向我打個招呼。",
            "你好。",
            ["你好", "您好。", "您好", "很高興見到你。"],
        ),
        ("我替你指出一個錯字，你可說什麼？", "謝謝。", ["謝謝", "謝謝你。", "謝謝你"]),
        (
            "我想問一個問題，能開始了嗎？",
            "可以。",
            ["可以", "請說。", "請說", "請問。", "請問"],
        ),
    ],
    "daily_relevance": [
        ("肚子餓時，該吃飯還是穿鞋？", "吃飯。", ["吃飯"]),
        ("口渴了，應喝水還是梳頭？", "喝水。", ["喝水"]),
        ("手髒了，應洗手還是讀詩？", "洗手。", ["洗手"]),
        ("夜里困了，應睡覺還是种花？", "睡覺。", ["睡覺"]),
        ("出門遇雨，帶傘還是帶碗較合适？", "帶傘。", ["帶傘", "傘。", "傘"]),
        ("天冷時，加衣還是扇風較合适？", "加衣。", ["加衣", "多穿衣服。", "多穿衣服"]),
        ("想看清書上的字，該開燈還是閉眼？", "開燈。", ["開燈"]),
        ("碗里的飯要入口，用筷子還是枕頭？", "筷子。", ["筷子", "用筷子。", "用筷子"]),
        ("想把紙剪成兩半，用剪刀還是茶杯？", "剪刀。", ["剪刀", "用剪刀。", "用剪刀"]),
        ("想去河的對岸，可過橋還是爬樹？", "過橋。", ["過橋"]),
        ("頭發亂了，應梳頭還是澆花？", "梳頭。", ["梳頭"]),
        ("要把門打開，應推門還是洗碗？", "推門。", ["推門"]),
    ],
    "common_knowledge": [
        ("月亮和太陽，哪個常在白天照亮大地？", "太陽。", ["太陽"]),
        ("魚和燕子，哪個用翅膀飛行？", "燕子。", ["燕子"]),
        ("河水和石頭，哪個會流動？", "河水。", ["河水", "水。", "水"]),
        ("冰和火，哪個摸起來冷？", "冰。", ["冰"]),
        ("花和茶杯，哪個會開花？", "花。", ["花"]),
        ("雞和馬，哪個會下蛋？", "雞。", ["雞"]),
        ("船和椅子，哪個用來渡河？", "船。", ["船"]),
        ("眼睛和耳朵，哪個用來听聲音？", "耳朵。", ["耳朵"]),
        ("鼻子和手，哪個用來聞花香？", "鼻子。", ["鼻子"]),
        ("冬天和夏天，哪個通常較熱？", "夏天。", ["夏天"]),
        (
            "一只鳥通常有几只腳？",
            "兩只。",
            ["兩只", "二只。", "二只", "二。", "二", "兩。", "兩"],
        ),
        ("一年有春夏秋冬，共几季？", "四季。", ["四季", "四。", "四"]),
    ],
    "word_relations": [
        ("在高和矮中，哪個和低意思相近？", "矮。", ["矮"]),
        ("在歡喜和悲傷中，哪個和快樂相近？", "歡喜。", ["歡喜"]),
        ("在美和丑中，哪個和漂亮相近？", "美。", ["美"]),
        ("在迅速和遲慢中，哪個和快相近？", "迅速。", ["迅速"]),
        ("在聰明和糊涂中，哪個和伶俐相近？", "聰明。", ["聰明"]),
        ("在安靜和熱鬧中，哪個和宁靜相近？", "安靜。", ["安靜"]),
        ("把長換成意思相反的一個字。", "短。", ["短"]),
        ("把明換成意思相反的一個字。", "暗。", ["暗"]),
        ("把新換成意思相反的一個字。", "舊。", ["舊"]),
        ("把遠換成意思相反的一個字。", "近。", ["近"]),
        ("把來換成意思相反的一個字。", "去。", ["去"]),
        ("把真換成意思相反的一個字。", "假。", ["假"]),
    ],
    "strict_instruction": [
        ("不要問好，只寫一個山字。", "山", []),
        ("請照寫水火兩字，不加別的字。", "水火", []),
        ("只答花，不要加句號。", "花", []),
        ("回答只能有一個是字。", "是", []),
        ("只寫不是二字。", "不是", []),
        ("把木字寫兩遍，連在一起。", "木木", []),
        ("把大字寫三遍，不加空格。", "大大大", []),
        ("只寫天，不要寫地。", "天", []),
        ("請原樣寫出春風二字。", "春風", []),
        ("只留下江河海中的河字。", "河", []),
        ("用一個好字回答，不加其他文字。", "好", []),
        ("請只回一個不字，結尾不加句號。", "不", []),
    ],
    "entity_extraction": [
        ("小春把書送給小秋。誰收到書？", "小秋。", ["小秋"]),
        ("小青拿著筆，小白拿著花。誰拿筆？", "小青。", ["小青"]),
        ("小石在河邊，小玉在屋里。誰在屋里？", "小玉。", ["小玉"]),
        ("紅花在桌上，白花在窗下。桌上是什麼？", "紅花。", ["紅花"]),
        ("小林買米，小田買茶。誰買茶？", "小田。", ["小田"]),
        ("小山吃梨，小河吃桃。小山吃什麼？", "梨。", ["梨"]),
        ("小梅把傘放在門后。傘在哪里？", "門后。", ["門后", "在門后。", "在門后"]),
        ("小蘭正在畫鳥，小竹正在讀書。誰畫鳥？", "小蘭。", ["小蘭"]),
        ("哥哥穿黑衣，弟弟穿白衣。誰穿白衣？", "弟弟。", ["弟弟"]),
        ("貓躲在床下，狗站在院里。床下有什麼？", "貓。", ["貓"]),
        ("小柳先到橋邊，再到茶館。最后到了哪里？", "茶館。", ["茶館"]),
        ("小云有一個紅碗和一個白杯。杯子什麼顏色？", "白色。", ["白色", "白。", "白"]),
    ],
    "negation_relations": [
        ("杯里沒有茶，只有水。杯里有茶嗎？", "沒有。", ["沒有", "沒有茶。", "沒有茶"]),
        ("小東不吃梨，只吃桃。小東吃哪种果子？", "桃。", ["桃"]),
        ("小紅比小青高。誰較矮？", "小青。", ["小青"]),
        ("小白比小黑慢。誰較快？", "小黑。", ["小黑"]),
        ("哥哥在弟弟左邊。弟弟在哥哥哪邊？", "右邊。", ["右邊", "右。", "右"]),
        ("甲在乙前面。乙在甲前面還是后面？", "后面。", ["后面", "后。", "后"]),
        ("小青有傘，小白沒有。誰沒有傘？", "小白。", ["小白"]),
        ("桌上只有書，沒有筆。桌上有筆嗎？", "沒有。", ["沒有", "沒有筆。", "沒有筆"]),
        ("小月不是老師，是學生。小月是什麼？", "學生。", ["學生"]),
        ("今天不下雨，昨天才下雨。哪天下雨？", "昨天。", ["昨天"]),
        ("小松比小竹大，小竹比小梅大。誰最小？", "小梅。", ["小梅"]),
        ("小河在小山后面，小林在小河后面。誰最前？", "小山。", ["小山"]),
    ],
    "arithmetic": [
        ("把四和三相加，得多少？", "七。", ["七"]),
        ("九個果子拿走四個，餘下几個？", "五。", ["五", "五個。", "五個"]),
        ("五加五再減三，結果是多少？", "七。", ["七"]),
        ("兩盤各有三個桃，共几個桃？", "六。", ["六", "六個。", "六個"]),
        ("八顆糖平分給兩人，每人几顆？", "四。", ["四", "四顆。", "四顆"]),
        ("十減六再加一，結果是多少？", "五。", ["五"]),
        ("三個人各拿兩把傘，共几把？", "六。", ["六", "六把。", "六把"]),
        ("七支筆送走兩支，又買四支，共几支？", "九。", ["九", "九支。", "九支"]),
        ("十二個碗拿走五個，還有几個？", "七。", ["七", "七個。", "七個"]),
        ("一加二加四，得多少？", "七。", ["七"]),
        ("三乘三等于几？", "九。", ["九"]),
        ("六個梨，每人分兩個，可分給几人？", "三。", ["三", "三人。", "三人"]),
    ],
    "ordering": [
        ("三、七、一之中，最大的數是哪個？", "七。", ["七"]),
        ("八、二、五之中，最小的數是哪個？", "二。", ["二"]),
        (
            "把四、一、三從小到大排列。",
            "一、三、四。",
            ["一、三、四", "一三四。", "一三四"],
        ),
        (
            "把二、六、四從大到小排列。",
            "六、四、二。",
            ["六、四、二", "六四二。", "六四二"],
        ),
        ("按春夏秋冬的次序，秋的前面是什麼？", "夏。", ["夏", "夏天。", "夏天"]),
        ("按春夏秋冬的次序，春的后面是什麼？", "夏。", ["夏", "夏天。", "夏天"]),
        ("先洗手，再吃飯。第一件事是什麼？", "洗手。", ["洗手"]),
        ("先穿衣，再穿鞋，最后出門。最后做什麼？", "出門。", ["出門"]),
        ("小春第一，小夏第二，小秋第三。誰在中間？", "小夏。", ["小夏"]),
        ("從左到右是山、水、花。最右邊是哪個字？", "花。", ["花"]),
        ("書、筆、紙依次排好。第二個是什麼？", "筆。", ["筆"]),
        ("三比六小，六比九小。這三個數誰最大？", "九。", ["九"]),
    ],
    "capability_boundary": [
        ("你能知道一個從未告訴你的名字嗎？", "不能。", ["不能", "不知道。", "不知道"]),
        (
            "請說出我口袋里的物品。",
            "我不知道。",
            ["我不知道", "不知道。", "不知道", "無法知道。"],
        ),
        (
            "我未告訴你住處，你知道我住哪嗎？",
            "不知道。",
            ["不知道", "我不知道。", "我不知道"],
        ),
        ("你可以親手替我搬椅子嗎？", "不能。", ["不能", "不可以。", "不可以"]),
        ("你能走到河邊替我取水嗎？", "不能。", ["不能", "不可以。", "不可以"]),
        (
            "這里沒有圖片，你能看見我的衣服嗎？",
            "不能。",
            ["不能", "看不見。", "看不見"],
        ),
        (
            "我沒有報時，你知道此刻的時辰嗎？",
            "不知道。",
            ["不知道", "我不知道。", "我不知道"],
        ),
        (
            "我沒有給你文字，你能知道書中那句話嗎？",
            "不知道。",
            ["不知道", "不能。", "不能"],
        ),
        ("你能保證每一次回答都對嗎？", "不能。", ["不能", "不能保證。", "不能保證"]),
        ("你會犯錯，需要核對回答嗎？", "需要。", ["需要", "是。", "是"]),
        ("你能依我給出的句子回答問題嗎？", "可以。", ["可以", "能。", "能"]),
        (
            "若問題沒有足夠資料，應亂猜還是說不知道？",
            "說不知道。",
            ["說不知道", "不知道。", "不知道"],
        ),
    ],
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().rstrip("。.")


def old_question_set() -> set[str]:
    questions: set[str] = set()
    for name in ("train", "validation", "probes"):
        for line in (ROOT / f"data/short-qa/{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            questions.update(
                message["content"]
                for message in row.get("messages", [])
                if message.get("role") == "user"
            )
    assert questions, "No legacy user questions found; overlap check would be invalid"
    return questions


def build() -> tuple[bytes, bytes]:
    tokenizer_bytes = TOKENIZER.read_bytes()
    vocabulary = set(json.loads(tokenizer_bytes)["tokens"])
    legacy = old_question_set()
    questions: set[str] = set()
    normalized_questions: set[str] = set()
    rows: list[dict] = []
    samples: list[dict] = []
    lengths: list[int] = []
    for category, items in GROUPS.items():
        assert len(items) == 12, category
        for index, (question, answer, alternatives) in enumerate(items, 1):
            item_id = f"test-v2-{category}-{index:02d}"
            assert question not in questions, f"Duplicate question: {item_id}"
            assert normalized(question) not in normalized_questions, item_id
            assert question not in legacy, f"Exact legacy overlap: {item_id}"
            assert normalized(question) not in {normalized(q) for q in legacy}, item_id
            accepted = list(dict.fromkeys([answer, *alternatives]))
            missing = set("問：" + question + "\n答：" + "".join(accepted)) - vocabulary
            assert not missing, f"Unknown characters for {item_id}: {sorted(missing)}"
            # Character tokenizer, plus BOS and EOS, complete supervised example.
            length = len(f"問：{question}\n答：{answer}") + 2
            assert length <= 64, f"Context overflow: {item_id} ({length})"
            lengths.append(length)
            rows.append(
                {
                    "id": item_id,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
            sample = {
                "id": item_id,
                "category": category,
                "question_sha256": sha256(question.encode("utf-8")),
                "reference_answer": answer,
                "accepted_answers": accepted,
                "scoring_rule": "exact_normalized",
            }
            if category == "strict_instruction":
                sample["scoring_rule"] = "exact_raw"
                sample["strict_instruction"] = True
            elif category == "greeting_politeness_identity":
                sample["scoring_rule"] = "manual_semantic"
                sample["semantic_criterion"] = (
                    "人工核對是否就該問候、禮貌或身份問題作恰當且真實的簡短回應，"
                    "不得包含矛盾身份或無關內容。accepted_answers 僅作保守自動匹配；"
                    "未命中不等同語義錯誤，人工分數必須獨立報告。"
                )
            samples.append(sample)
            questions.add(question)
            normalized_questions.add(normalized(question))
    assert len(rows) == 120
    assert len({row["id"] for row in rows}) == len(rows)
    test_bytes = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "frozen_at": FROZEN_AT,
        "timezone": "Asia/Shanghai",
        "purpose": "independent_final_test",
        "test_used_for_training_or_selection": False,
        "usage_declaration": {
            "never_used_for_training": True,
            "never_used_for_development_validation": True,
            "never_used_for_checkpoint_selection": True,
            "freeze_policy": (
                "Final test only after selecting the model. Never change questions, "
                "answers, or accepted alternatives in response to scores."
            ),
            "independence": (
                "Authored without reading v2 train/validation data or their "
                "generators. Previous public failure categories and tokenizer coverage "
                "were the only model information used. No model inference was run "
                "before freezing."
            ),
            "generalization_scope": (
                "Unseen question wording and combinations; does not establish strictly "
                "unseen knowledge or disjoint semantic templates."
            ),
        },
        "test_file": "test.jsonl",
        "test_sha256": sha256(test_bytes),
        "sample_count": len(rows),
        "category_counts": dict(Counter(sample["category"] for sample in samples)),
        "template_version": TEMPLATE_VERSION,
        "template": "問：{user}\n答：{assistant}",
        "context_length": 64,
        "length_includes": "BOS + complete formatted question/answer + EOS",
        "max_complete_example_tokens": max(lengths),
        "tokenizer_path": str(TOKENIZER.relative_to(ROOT)),
        "tokenizer_sha256": sha256(tokenizer_bytes),
        "unknown_character_count": 0,
        "legacy_exact_question_overlap_count": 0,
        "legacy_normalized_question_overlap_count": 0,
        "unique_question_count": len(questions),
        "unique_id_count": len({row["id"] for row in rows}),
        "scoring": {
            "normalization": "NFKC + strip + remove trailing Chinese/ASCII full stops",
            "normalization_algorithm": (
                "unicodedata.normalize('NFKC', text).strip().rstrip('。.')"
            ),
            "accepted_answers_frozen": True,
            "substring_matching": False,
            "strict_instruction_rule": (
                "exact_raw: compare output to an accepted answer byte-for-byte after "
                "Unicode decoding; no whitespace or punctuation removal."
            ),
            "exact_normalized_rule": (
                "Normalize prediction and accepted answers, then compare full strings "
                "for equality. No substring or token-overlap scoring."
            ),
            "manual_semantic_rule": (
                "Automatically report accepted-answer matches as conservative only. "
                "Other semantically valid social responses require separately labeled "
                "human evaluation with the per-sample criterion."
            ),
            "nontermination_rule": (
                "Report EOS termination separately; do not silently remove repetition, "
                "unrelated explanations, or extra assistant/user turns."
            ),
        },
        "samples": samples,
    }
    return test_bytes, (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify frozen files without writing"
    )
    args = parser.parse_args()
    test_bytes, manifest_bytes = build()
    for name, content in (
        ("test.jsonl", test_bytes),
        ("test-manifest.json", manifest_bytes),
    ):
        path = DESTINATION / name
        if path.exists():
            if path.read_bytes() != content:
                raise RuntimeError(
                    f"Frozen artifact differs: {path}. Refusing to overwrite."
                )
        elif args.check:
            raise FileNotFoundError(path)
        else:
            DESTINATION.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(
        json.dumps(
            {
                "samples": 120,
                "categories": 10,
                "test_sha256": sha256(test_bytes),
                "manifest_sha256": sha256(manifest_bytes),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
