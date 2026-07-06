# Pre-Registration: Annotation Protocol & Methods

*Hinglish Speech-to-Sentiment Pipeline study. This document is written and timestamped **before any experiments are run or any results are seen**. Companion to the pipeline foundation document. Lock this (a dated commit or repository tag is sufficient) before touching the data.*

---

# PART A — Annotation Protocol

## A.1 Purpose

To produce a gold-standard, utterance-level sentiment label for each utterance in the **evaluation set** of code-switched Hindi-English (Hinglish) speech. These labels are the ground truth against which every model's prediction — on both the clean gold transcript and the ASR hypothesis — is scored. Training data is *not* annotated here; the encoders fine-tune on existing text corpora (SentiMix etc.) and the LLMs are prompted, so annotation effort is confined to the test set.

## A.2 What is annotated, and from what

- **Unit:** one utterance (one transcribed turn/segment as delimited by the source corpus).
- **Source of truth for the label:** the **gold human transcript** (text), *not* the audio prosody.
  - *Why:* this study measures how **ASR text errors** degrade **text-based sentiment**. The gold label must be the sentiment a perfect transcript carries, so that any model failure on the ASR hypothesis is attributable to transcription error, not to prosody the text never contained. Mixing prosodic sentiment into the gold label would confound the very thing being measured.
  - **Audio may be played only to disambiguate a written word** (transliteration ambiguity, an unclear token), never to add sentiment the text does not express.

> **Paper tip:** State this choice explicitly in the paper and defend it in one sentence. A reviewer *will* ask "why not prosody?" — the answer is that prosodic sentiment is a separate (multimodal) research question and including it would break the attribution of error to the ASR text channel.

## A.3 Label scheme

**Primary scheme — 3 classes** (aligns with SemEval SentiMix, keeps agreement high):

| Label | Definition |
|---|---|
| **Positive** | The utterance expresses a favourable evaluation, approval, satisfaction, praise, or positive emotion toward its target. |
| **Negative** | The utterance expresses an unfavourable evaluation, disapproval, dissatisfaction, criticism, or negative emotion toward its target. |
| **Neutral** | No evaluative stance: factual statements, questions seeking information, greetings, logistics, or balanced statements with no dominant polarity. |

**Optional 4th class — `Mixed/Conflicting`** (recommended; switch-heavy utterances often carry both): use when the utterance contains **both** a clear positive and a clear negative evaluation and neither dominates (e.g., *"movie acchi thi but ending was weak"*). If you keep this class, report results both 3-class (with Mixed folded into the dominant polarity, or dropped) and 4-class, so comparison to prior 3-class work stays possible.

> **Decision:** Lock the scheme now. Recommended: **annotate at 4-class, report primarily at 3-class.** Going from 4→3 after the fact is lossless; the reverse is not.

## A.4 Decision rules (apply in order)

1. **Target the speaker's expressed stance**, not your own reaction or the topic's general valence. "He died" is Negative only if the speaker expresses negativity; as a bare fact it is Neutral.
2. **Sentiment-bearing token at a switch point counts fully.** If the polarity word is the code-switched one (English word in a Hindi frame or vice-versa), it determines the label exactly as a non-switched word would. *(This is the phenomenon the study targets — do not down-weight it.)*
3. **Sarcasm / irony → label the intended meaning, not the literal one.** "Wah, kya service hai" said about bad service is **Negative**. If sarcasm cannot be determined from the transcript alone, you may play audio *once* to check; if still ambiguous, mark Neutral and flag.
4. **Negation flips polarity** ("acchi nahi thi" = Negative). Handle multi-word and code-switched negation ("not acchi", "acchi nahi").
5. **Questions** are Neutral unless they carry clear evaluative loading ("Why is this app so useless?" → Negative).
6. **Intensity does not change class** — mild and strong positives are both Positive. (No intensity sub-scale in the primary scheme.)
7. **Mixed** (if used) only when both poles are *clearly present and balanced*; a strong positive with a minor caveat stays Positive.
8. **Comparative statements** take the polarity toward the utterance's main target ("X is better than Y" → Positive toward X).
9. **Non-Hinglish / no-content utterances** (pure backchannel "hmm", inaudible, single filler) → mark **Exclude**; these are dropped before analysis, not labelled Neutral.

## A.5 Annotators & process

- **Annotators:** ≥2, both fluent bilingual Hindi-English readers comfortable with romanized Hinglish and Devanagari.
- **Independent double annotation:** every utterance labelled independently by both annotators with no communication.
- **Calibration round:** before the real set, both annotate the **same 50 practice utterances** (not part of the test set), then reconcile and refine these rules. Refinements made during calibration are allowed; **no rule changes after the real annotation begins.**
- **Adjudication:** disagreements resolved by (a) discussion to consensus, or (b) a third senior annotator. Record the original disagreement *and* the final label.
- **Blinding:** annotators see only the gold transcript (and audio on demand per A.2). They do **not** see any model output or any ASR hypothesis — the gold labels must be model-independent.

## A.6 Inter-annotator agreement (reported, not optimised)

- Compute **Cohen's κ** (two annotators) on the raw, pre-adjudication labels.
- Report κ overall **and** separately on the **switch-containing** subset (agreement is expected to be lower there — that is itself informative).
- Report the confusion matrix between annotators (which class pairs are confused).
- **Pre-committed threshold:** if overall κ < 0.6, the protocol is judged insufficiently reliable — pause, revise rules, re-run calibration, and re-annotate. Do not proceed to results on a low-κ set.

## A.7 Released artifact

The sentiment-annotated test set (transcripts + labels + κ + annotation guidelines = this Part A) is released on publication. This artifact has standalone citation value, independent of the modelling results.

---

# PART B — Pre-Registered Methods

## B.1 Research questions and pre-registered predictions

- **RQ1.** How much does code-switched ASR error degrade downstream sentiment macro-F1?
  - *Prediction P1:* sentiment macro-F1 on ASR hypotheses is **lower** than on gold transcripts for every model (retention < 1.0).
- **RQ2.** Is the degradation concentrated at code-switch points?
  - *Prediction P2:* the share of sentiment label-flips attributable to switch-adjacent ASR errors is **disproportionately high** relative to the share of tokens that are switch-adjacent.
- **RQ3.** Does WER predict sentiment survival?
  - *Prediction P3:* per-utterance WER and sentiment-retention correlate **weakly** (|r| well below what a "WER is a sufficient proxy" view would predict) — establishing the evaluation-validity point.
- **RQ4.** Which sentiment model family is most robust to ASR error?
  - *Prediction P4 (directional, lower confidence):* prompted LLMs degrade **less** than fine-tuned encoders, because they can recover meaning from context around a corrupted token; code-mixed-specific encoders (HingBERT/HingRoBERTa) outperform general multilingual encoders on clean text but the robustness gap may narrow under error. *(Logged as a directional guess; the study is powered to confirm or refute it.)*

> Recording predictions now is the whole point of pre-registration: it prevents post-hoc storytelling. P4 is deliberately flagged as low-confidence so a null or reversed result is reported as a finding, not buried.

## B.2 Data

- **Pilot / primary set:** **HiACC** (code-switched Hinglish, adults + children). End-to-end pipeline validation and the headline switch-point analysis.
- **Scale-up set:** a **code-switched slice of IndicVoices** for a larger, more spontaneous robustness number.
- **Optional controlled-noise set (Path C):** spoken/voiced **SentiMix** utterances under graded noise, only if recording resources allow; framed explicitly as the controlled condition.

**Pre-committed sampling rule (lock before sampling):**
- Eligibility: an utterance enters the candidate pool iff it (a) contains ≥1 intra-sentential language switch (by word-level LID), and (b) is not marked Exclude per A.4.9.
- Target test-set size: **N = 1,000 utterances** (floor 500, ceiling 1,500), sampled by **fixed random seed** from the eligible pool, stratified to avoid a single speaker/domain dominating.
- The seed, the eligible-pool count, and the realised class distribution are recorded **before** any model is run.

> **Paper tip:** Writing "N=1,000, seed fixed, stratified, recorded before modelling" into the methods is exactly what disarms the "you cherry-picked easy examples" critique. The credibility comes from committing in advance, not from the number itself.

## B.3 Systems

**ASR front end (2–4 models spanning the paradigm shift):**
- IndicConformer-600M (all-22-language, the new baseline)
- IndicWhisper and/or Whisper-large-v3 (per-language / general anchor)
- Sarvam audio model (Indic, code-mix-native)
- *(optional)* one frontier speech-LLM (e.g., Gemini / Omnilingual)

All ASR models run in inference only, default decoding, no task-specific fine-tuning, identical audio pre-processing (16 kHz). Decoding settings fixed and logged.

**Sentiment back end (three families):**
- Code-mixed encoders: HingBERT, HingRoBERTa
- General multilingual encoders: MuRIL, XLM-R (and mBERT/IndicBERT as references)
- LLMs: one frontier general LLM + one Indic LLM, zero-shot and few-shot, with a **fixed, pre-written prompt** (logged verbatim).

Encoders are fine-tuned on existing **text** sentiment data (SentiMix and compatible sets) using a fixed hyperparameter recipe chosen on a validation split **before** the test set is touched. The same trained checkpoints are then evaluated on both gold and ASR inputs — no per-condition retraining.

## B.4 Procedure

1. **Transcribe.** Run every ASR model over the test audio → one ASR hypothesis per (utterance × ASR model).
2. **Dual-input sentiment.** Run every sentiment model on (a) the gold transcript and (b) each ASR hypothesis.
3. **Switch-point tagging.** Word-level LID tags each token; flag switch-adjacent tokens. Map each ASR error to switch-adjacent vs. non-switch, and tag whether the corrupted token was sentiment-bearing (from a sentiment lexicon + the gold label rationale).
4. **Error bucketing.** Partition utterances into "≥1 ASR error" vs. "error-free"; report sentiment performance per bucket, not only pooled.
5. **Controlled error sweep (optional, on the voiced-text set).** Inject ASR-style errors at graded rates (e.g., 0/20/40/60/80/100%) to draw a clean degradation curve, mirroring the established robust-SLU injection method.

## B.5 Metrics (pre-specified)

- **ASR:** WER, CER, **switch-point error rate** (error rate on switch-adjacent tokens).
- **Sentiment:** macro-F1 (**primary**), accuracy and per-class F1 (secondary).
- **Propagation (the paper's own measures):**
  - **Sentiment retention** = macro-F1(ASR) / macro-F1(gold), per ASR × sentiment pair.
  - **Flip rate** = fraction of utterances whose predicted label changes gold → ASR.
  - **Switch-attributable flip share** = fraction of flips traceable to a switch-adjacent ASR error.
  - **WER–retention correlation** = per-utterance Pearson/Spearman r (the evaluation-validity headline).

## B.6 Analysis & decision criteria

- **P1 confirmed** iff retention < 1.0 across models (report effect sizes, not just direction).
- **P2 confirmed** iff switch-attributable flip share significantly exceeds the switch-adjacent token share (test against that baseline rate).
- **P3 confirmed** iff WER–retention |r| is low (report r with CI; interpret the magnitude, not a p-value alone).
- **P4** reported as observed regardless of direction; if encoders prove more robust than LLMs, that is the finding.
- **Significance:** bootstrap confidence intervals over utterances for all headline numbers; correct for multiple comparisons across the ASR × sentiment grid.
- **The headline figure** (committed now): per-utterance scatter of **WER (x) vs. sentiment retention (y)**, coloured by switch-point involvement.

## B.7 Reproducibility

Released on publication: the annotated test set (Part A artifact), the fixed prompts, the encoder fine-tuning recipe and seeds, ASR decoding configs, and the analysis code. Anyone re-running the fixed seed reproduces the exact test set.

---

## What is locked by this document (the pre-registration commitments)

1. Label scheme (4-class annotate / 3-class report) and the A.4 decision rules.
2. Gold sentiment is taken from the **transcript**, not prosody.
3. Test-set size **N=1,000** (500–1,500), eligibility rule, fixed sampling seed, stratification.
4. The ASR set, the sentiment set, the fixed prompts, and the pre-chosen fine-tuning recipe.
5. The four metrics of propagation and the headline scatter figure.
6. The four predictions (P1–P4) and their confirmation criteria.
7. κ < 0.6 → revise-and-re-annotate; do not report results on a low-κ set.

*Anything changed after this point is reported in the paper as a deviation from pre-registration, with the reason.*
