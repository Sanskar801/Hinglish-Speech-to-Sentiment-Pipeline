# Hinglish Speech-to-Sentiment Pipeline

## Vision

Code-switched Hindi-English (Hinglish) speech is hard for ASR systems in a
specific way: transcription errors concentrate at the exact points where the
language switches mid-utterance. This project studies what that costs
downstream sentiment analysis — the hypothesis being that errors cluster at
code-switch boundaries, and that the switched word is often the one carrying
the sentiment ("movie acchi thi but the ending was *weak*"). The full research
design — pre-registered annotation protocol, ASR/sentiment model comparison,
propagation metrics (retention, flip rate, switch-attributable flip share,
WER-retention correlation) — is written up in [`docs/`](docs/).

That full study is a multi-month research effort (real ASR models, a
human-annotated Hinglish speech corpus, fine-tuned sentiment encoders). This
repo currently implements the first building block it depends on: reliably
telling, token by token, which language a Hinglish sentence is switching
between.

## Status

**Built and working:**

- **Token-level language identification** (`src/hinglish_pipeline/lid.py`) —
  a char n-gram (1-3 gram) logistic-regression classifier, with a dictionary
  fast-path for common function words, trained on a curated ~370-word
  Hindi/English seed vocabulary (`wordlists.py`). Held-out accuracy/macro-F1
  on a stratified split is computed at runtime by `LanguageIdentifier.evaluate()`
  (currently ~90% macro-F1 — see `demo.py` output).
- **Roman → Devanagari transliteration** (`src/hinglish_pipeline/transliteration.py`) —
  a hand-verified lookup table for the curated Hindi vocabulary
  (`devanagari_map.py`), falling back to `indic-transliteration`'s
  ITRANS→Devanagari rule engine for out-of-vocabulary Hindi tokens.

**Known limitations, stated honestly:**

- The wordlists are a curated seed set (~370 words), not a large corpus —
  the classifier generalizes past them via char n-grams, but coverage is
  narrower than a production LID model trained on a real code-mixed corpus
  (e.g. LinCE) would give.
- The ITRANS fallback can't resolve vowel-length ambiguity in informal
  romanization (e.g. "acha" vs. "achha" both intend "अच्छा") — a real fix is
  a trained transliteration model. I evaluated AI4Bharat's IndicXlit for
  this; it depends on `fairseq`, which needs a C++ build toolchain not
  available in this environment, so it's tracked as roadmap work rather than
  silently worked around.
- Two Hindi/English wordlist entries can collide as cross-lingual homographs
  (e.g. "the" is both the English article and a Hindi plural past-tense
  form) — resolved for now by favoring the English reading, since a
  context-free token classifier can't use sentence context to disambiguate.
  This is exactly the kind of switch-point ambiguity the annotation protocol
  in `docs/` is designed to handle at the sentence level.

**Not built yet (roadmap, see `docs/`):**

- Real ASR front end (the current pipeline concept assumes simulated/text-level
  noise injection as a stand-in, not real speech input).
- Real sentiment back end (code-mixed encoders like HingBERT/HingRoBERTa,
  general multilingual encoders, or prompted LLMs) — no sentiment classifier
  is implemented in this repo yet.
- The annotated evaluation corpus, propagation metrics, and the pre-registered
  experimental protocol described in `docs/`.

## How to run

```bash
uv sync
python demo.py "yeh movie bahut acha tha but the ending was terrible"
```

Prints each token's language tag, its Devanagari form (for Hindi tokens), and
the LID classifier's held-out accuracy/macro-F1.

## Repo layout

```
src/hinglish_pipeline/
  lid.py              # token-level language ID
  transliteration.py  # Roman -> Devanagari
  devanagari_map.py   # hand-verified Hindi lookup table
  wordlists.py        # curated Hindi/English seed vocabulary
demo.py               # CLI demo
docs/                 # research vision + pre-registered protocol
```
