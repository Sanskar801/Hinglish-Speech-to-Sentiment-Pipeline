"""Demo: token-level language ID + Roman-to-Devanagari transliteration
on a Hinglish sentence.

Usage:
    python demo.py "yeh movie bahut acha tha but the ending was terrible"
    python demo.py            # uses a built-in sample sentence
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hinglish_pipeline.lid import LanguageIdentifier
from hinglish_pipeline.transliteration import transliterate_hindi_tokens

SAMPLE_SENTENCE = "yeh movie bahut acha tha but the ending was terrible"


def run(sentence: str) -> None:
    lid = LanguageIdentifier()
    tagged = lid.tag_sentence(sentence)
    tokens = [tok for tok, _ in tagged]
    tags = [tag for _, tag in tagged]
    devanagari = transliterate_hindi_tokens(tokens, tags)

    col1 = max(len(t) for t in tokens + ["token"])
    print(f"{'token'.ljust(col1)}  lang   devanagari")
    print("-" * (col1 + 20))
    for tok, tag, dev in zip(tokens, tags, devanagari):
        dev_display = dev if tag == "hi" else ""
        print(f"{tok.ljust(col1)}  {tag:<5}  {dev_display}")

    eval_result = lid.evaluate()
    print()
    print(
        f"LID classifier held-out eval: accuracy={eval_result.accuracy} "
        f"macro_f1={eval_result.macro_f1} "
        f"(train={eval_result.n_train}, test={eval_result.n_test})"
    )


if __name__ == "__main__":
    sentence = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else SAMPLE_SENTENCE
    run(sentence)
