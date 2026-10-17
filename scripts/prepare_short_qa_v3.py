"""Build a versioned, development-guided extension of the frozen v2 data.

The frozen development questions/answers remain byte-identical to v2. New
training records teach prompt wording revealed as a weakness by development
analysis; no exact normalized development question is admitted to training.
No independent evaluation file or model output is read by this generator.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from prepare_short_qa_v2 import (
    ANTONYMS,
    COPY_WORDS,
    DEFAULT_TOKENIZER,
    NUMBERS,
    ROOT,
    SYNONYMS,
    normalized_question,
    record,
    remove_reserved_questions,
    validate,
)

from tinyllm.sft_data import read_conversations

DEFAULT_BASE = ROOT / "data/short-qa-v2"
DEFAULT_OUTPUT = ROOT / "data/short-qa-v3"
SEED = 2026101803
V2_SHA256 = {
    "train": "11f356dbc6737ce683c48bdb9c19d67a8312cb5d06d7f9443eecd7dc4fd48dcd",
    "validation": "548a75d2d65ee1cbf00aa52c895d1de2c1559b3b56f52aad6876ec8048cacf0a",
}
COPY_PHRASES = (
    "春風和月光",
    "山上的樹",
    "河邊的花",
    "窗前月光",
    "春天的花",
    "白云和天空",
    "紅花和綠葉",
    "高山流水",
    "早上好",
    "晚上好",
    "明天見",
    "不用謝",
    "請進來坐",
    "保持安靜",
    "認真讀書",
    "每天寫字",
    "先喝水",
    "再吃飯",
    "讀書和寫字",
    "小明在讀書",
    "小紅在寫字",
    "小青在院中",
    "小林在門口",
    "小王拿著書",
    "小李拿著筆",
    "小玉在喝水",
    "小花在澆花",
    "今天晴",
    "明天下雨",
    "春夏秋冬",
    "東南西北",
    "上下左右",
    "一二三四五",
    "紅色的花",
    "桌上的書",
    "門前的樹",
    "月光照著院子",
    "朋友來了",
    "家人都好",
    "平安快樂",
)


def load_base(base: Path) -> tuple[dict[str, list[dict[str, Any]]], bytes]:
    """Require the frozen v2 version, without opening any evaluation artifacts."""
    splits = {}
    for split in ("train", "validation"):
        path = base / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != V2_SHA256[split]:
            raise ValueError(f"Frozen v2 {split} SHA-256 differs: {digest}")
        splits[split] = read_conversations(path)
    return splits, (base / "validation.jsonl").read_bytes()


def extend_training(
    splits: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    train = list(splits["train"])
    dev = splits["validation"]
    dev_questions = {normalized_question(row["messages"][0]["content"]) for row in dev}
    seen = {normalized_question(row["messages"][0]["content"]) for row in train}
    added: Counter[str] = Counter()
    excluded_dev: Counter[str] = Counter()
    duplicate_candidates = 0

    def add(category: str, question: str, answer: str) -> None:
        nonlocal duplicate_candidates
        key = normalized_question(question)
        if key in dev_questions:
            excluded_dev[category] += 1
            return
        if key in seen:
            duplicate_candidates += 1
            return
        seen.add(key)
        sample_id = f"train-{category}-v3-{added[category]:04d}"
        train.append(record(sample_id, question, answer))
        added[category] += 1

    # Teach a wrapper on other authored questions for the same trained intent.
    # Exact development prompts are excluded above, even when labels are shared.
    categories: dict[str, list[dict[str, Any]]] = {}
    for row in splits["train"]:
        categories.setdefault(row["id"].split("-")[1], []).append(row)
    for category, wrapper in [
        ("conversation", "請回應這句話："),
        ("facts", "請回答："),
    ]:
        source = sorted(categories[category], key=lambda row: row["id"])
        for row in source:
            question, answer = [message["content"] for message in row["messages"]]
            add(category, wrapper + question, answer)
        # A second instruction expresses an ordinary request for a short reply.
        # One authored question per intent/fact avoids redundant prefix flooding.
        for row in source[::5]:
            question, answer = [message["content"] for message in row["messages"]]
            if category == "conversation":
                question = "有人說：" + question + "你會怎麼回答？"
            else:
                question = "請簡短回答，" + question
            add(category, question, answer)

    # Copy targets range from one character to short meaningful phrases. Answers
    # retain every character exactly; sentence punctuation is never appended.
    for word in COPY_WORDS:
        for question in [
            f"請將這些字原樣寫出：{word}",
            f"請把下面的字照樣寫出：{word}",
            f"只寫出冒號后面的字：{word}",
        ]:
            add("copy", question, word)
    for phrase in COPY_PHRASES:
        add("copy", f"請將這些字原樣寫出：{phrase}", phrase)
        add("copy", f"請照著寫：{phrase}", phrase)

    for source, relation in [(ANTONYMS, "相反"), (SYNONYMS, "相近")]:
        for line in source.strip().splitlines():
            left, right = line.split()
            pairs = (
                [(left, right), (right, left)]
                if relation == "相反"
                else [(left, right)]
            )
            kind = "字" if relation == "相反" else "詞"
            for word, answer in pairs:
                add("words", f"找一個和{word}意思{relation}的{kind}。", answer + "。")
                add("words", f"請找出意思和{word}{relation}的{kind}。", answer + "。")

    for a, b in itertools.product(range(11), repeat=2):
        x, y = NUMBERS[a], NUMBERS[b]
        if a + b <= 10:
            answer = NUMBERS[a + b] + "。"
            add("arithmetic", f"請計算{x}和{y}的和。", answer)
            add("arithmetic", f"請算出：{x}加{y}。", answer)
        if a >= b:
            answer = NUMBERS[a - b] + "。"
            add("arithmetic", f"請計算{x}減{y}的結果。", answer)
            add("arithmetic", f"請算出：{x}減{y}。", answer)

    random.Random(SEED).shuffle(train)
    result = {"train": train, "validation": list(dev)}
    augmentation = {
        "added": dict(sorted(added.items())),
        "excluded_exact_development_questions": dict(sorted(excluded_dev.items())),
        "duplicate_candidates": duplicate_candidates,
    }
    return result, augmentation


def readme(stats: dict[str, Any], augmentation: dict[str, Any]) -> str:
    excluded_development = json.dumps(
        augmentation["excluded_exact_development_questions"],
        ensure_ascii=False,
        sort_keys=True,
    )
    categories = "\n".join(
        f"| {category} | {count} | {augmentation['added'].get(category, 0)} | 25 |"
        for category, count in stats["train"]["categories"].items()
    )
    return f"""# Short QA v3: development-guided prompt coverage

本版本在冻结 v2 的 2,889 条训练问答上，加入由开发助手编写的合成短问答规则。
规则位于 `scripts/prepare_short_qa_v3.py`，沿用仓库 MIT 许可。
**这是根据开发验证错误做出的训练迭代，不是独立盲测。**
没有读取封存测试题、测试输出或将开发验证行直接加入训练。

## 为什么增加这些样本

v2 开发验证显示，模型能处理部分提取、先后和否定问题，但在复制、基础常识、
算术和对话的新问法上仍有困难。审计发现五类开发问题全部采用训练中未出现的
包装模板，75 条开发问题还包含本轮 SFT 训练输入未出现的字符。
这些字在原词表内，因而不是 UNK；问题在于指令表达覆盖。

v3 教模型把自然指令作用于已经学过的内容：

- 回应与常识：同一意图的其他已编写问法加上“請回應這句話：”或“請回答：”；
  每个意图或事实再增加一个普通的简短回答请求。
- 复制：要求原样输出已知词语，以及有实际意义的短语和短句，保留精确字形。
- 词义：用“找一個和……意思相反/相近……”等表达提问，答案仍是已校验的词义对。
- 算术：零至十范围内的有效加减加入“請計算”和“請算出”表达，不涉及负数。

所有候选问题先做 NFKC + casefold + 空白压缩；和 200 条开发问题精确重合的
候选会被拒绝，并报告排除计数。只是共享事实、答案或模板不等于独立测试：
开发验证已经参与分析和改进，因此得分只能用于开发诊断和选 checkpoint。
独立测试须保持封存，待训练方案冻结后一次性评估。

## 版本和规模

- v2 所有文件保持原样。
- v3 `validation.jsonl` 与 v2 的文件逐字节相同，SHA-256 为
  `{V2_SHA256["validation"]}`。
- v2 训练来源 SHA-256 为 `{V2_SHA256["train"]}`，生成器会验证版本。
- v3 训练共 {stats["train"]["examples"]} 条，开发验证仍为 200 条。
  最长移位输入 {stats["train"]["max_input_tokens"]} token，最长回答含 EOS
  {stats["train"]["max_answer_tokens_with_eos"]} token；全部 0 UNK，窗口仍为 64。

| 类别 | v3 训练 | 本版新增 | 开发验证 |
| --- | ---: | ---: | ---: |
{categories}

精确开发问题排除计数：`{excluded_development}`。
重复候选排除数：{augmentation["duplicate_candidates"]}。
JSONL 仅包含 `id` 和 `messages`，类别仍由 ID 第二段识别。

## 复现

```sh
python scripts/prepare_short_qa_v3.py
python scripts/prepare_short_qa_v3.py --check
```

可指定 `--base PATH --tokenizer PATH --output PATH`；base 必须是上述冻结 v2。
`--reserved-file PATH` 可重复传入，只按用户问题排除精确重合训练记录，打印数量；
若它与开发验证有重合则报错，避免改变固定开发集。没有默认测试路径。
如使用此选项，`--check` 时应传相同文件。固定 seed 为 {SEED}。
编码复用 `tinyllm.sft_data` 接口，严格拒绝 UNK、超长、重复或跨划分重合问题；
没有运行时繁简转换、字符替换、截断或以模型输出作为标签。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reserved-file", type=Path, action="append", default=[])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base, dev_bytes = load_base(args.base)
    splits, augmentation = extend_training(base)
    if args.reserved_file:
        removed = remove_reserved_questions(splits, args.reserved_file)
        if removed["validation"]:
            raise ValueError("Reserved files overlap fixed development questions")
        print(json.dumps({"reserved_questions_removed": removed}, ensure_ascii=False))
        augmentation["added"] = dict(
            sorted(
                Counter(
                    row["id"].split("-")[1]
                    for row in splits["train"]
                    if "-v3-" in row["id"]
                ).items()
            )
        )
    stats = validate(splits, args.tokenizer)
    train_bytes = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in splits["train"]
    ).encode("utf-8")
    documents = {
        "train.jsonl": train_bytes,
        "validation.jsonl": dev_bytes,
        "README.md": readme(stats, augmentation).encode("utf-8"),
    }
    if args.check:
        for name, expected in documents.items():
            path = args.output / name
            if not path.is_file() or path.read_bytes() != expected:
                raise ValueError(f"Generated content differs from {path}")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, content in documents.items():
            (args.output / name).write_bytes(content)
    print(
        json.dumps(
            {"stats": stats, "augmentation": augmentation}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
