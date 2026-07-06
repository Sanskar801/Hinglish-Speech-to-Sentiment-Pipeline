"""Roman -> Devanagari transliteration for Hindi-tagged tokens.

Primary path: a hand-verified lookup table (devanagari_map.py) covering
the curated Hindi vocabulary that also trains the language-ID classifier.
Fallback path: `indic_transliteration`'s ITRANS -> Devanagari rule engine
for Hindi tokens outside that table.

Known limitation of the ITRANS fallback: informal Hinglish romanization
does not encode vowel length or schwa deletion unambiguously (e.g. "acha"
vs. "achha" both intend "अच्छा"), so the rule-based engine can mis-render
out-of-vocabulary words. The correct fix is a trained transliteration
model (e.g. AI4Bharat's IndicXlit), which was evaluated for this project
but depends on `fairseq`, which requires a C++ build toolchain not
available in this environment -- tracked as roadmap work, not silently
worked around.
"""

from __future__ import annotations

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate as _itrans_transliterate

from .devanagari_map import DEVANAGARI_MAP

_TRAILING_VIRAMA = "्"  # halant -- Hindi orthography drops the
# word-final schwa marker that strict ITRANS/Sanskrit conventions add.


def _itrans_fallback(token: str) -> str:
    out = _itrans_transliterate(token, sanscript.ITRANS, sanscript.DEVANAGARI)
    if out.endswith(_TRAILING_VIRAMA):
        out = out[:-1]
    return out


def transliterate_token(token: str) -> str:
    """Roman -> Devanagari for a single Hindi token."""
    t = token.lower().strip(".,!?\"'():;")
    if t in DEVANAGARI_MAP:
        return DEVANAGARI_MAP[t]
    return _itrans_fallback(t)


def transliterate_hindi_tokens(
    tokens: list[str], tags: list[str]
) -> list[str]:
    """Transliterate only the tokens tagged "hi"; others pass through
    unchanged."""
    if len(tokens) != len(tags):
        raise ValueError("tokens and tags must be the same length")
    return [
        transliterate_token(tok) if tag == "hi" else tok
        for tok, tag in zip(tokens, tags)
    ]
