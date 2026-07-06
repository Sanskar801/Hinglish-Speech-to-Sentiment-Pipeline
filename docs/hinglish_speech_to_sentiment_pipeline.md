# Foundation: End-to-End Hinglish Speech-to-Sentiment Pipeline

*Preliminary research for starting the unified ASR → sentiment study. Companion to the Multilingual ASR and Code-Mixed Sentiment foundation documents. Knowledge current to mid-2026; fast-moving vendor/model figures should be re-verified against primary sources before citing.*

---

## 1. Scope and the Research Question

This project chains two systems you have already mapped separately: a **code-switching (Hinglish) ASR front end** and a **sentiment classifier back end**, into a single pipeline — Hindi-English code-switched **speech → transcript → sentiment label** — and studies the *interaction* between them rather than either component alone.

The single research question, stated tightly:

> **How much does code-switched ASR error degrade downstream sentiment classification, where in the utterance does the damage concentrate, and which class of sentiment model (fine-tuned code-mixed encoder vs. prompted LLM) is most robust to it?**

The unifying thread between your two topics is **code-mixing**: it is the hardest part of Hinglish ASR (switch points) *and* the entire subject of code-mixed sentiment. The hypothesis worth pre-registering is that **errors cluster at code-switch boundaries**, and that those are exactly the tokens sentiment most depends on (the sentiment-bearing word is often the switched one — "movie acchi thi but ending was *weak*").

> **Paper tip:** This is one paper with one question, not two evaluations under one title. Keep the framing on the *interaction* — the moment you describe ASR results and sentiment results in separate breath, reviewers read it as stapled-together. Everything routes back to "what does the transcription error *cost* the sentiment decision."

---

## 2. Why This Is a Real Gap (Motivation)

Three literatures exist and none of them meet at your point:

1. **ASR-robustness / error-propagation for NLU** is a mature line of work — but almost entirely in **English** and on **task-oriented** intent/slot tasks (voice assistants). Benchmarks like ASR-GLUE explicitly include sentiment, and multiple papers quantify BERT/RoBERTa degradation as injected ASR error rises. The *method* is established; the *language setting* is not.
2. **Code-mixed (Hinglish) sentiment** is active and well-resourced — but it almost universally assumes **clean, written text** as input. It never asks what happens when the text came out of a recognizer.
3. **Code-switched Hinglish ASR** is active — but it stops at **WER/CER** and never asks what the errors *do* downstream.

The intersection — *code-switched speech evaluated by its downstream sentiment fidelity* — is essentially open. This matters because WER is a poor proxy here: an ASR error on a function word ("the") is harmless to sentiment, while an error on the one switched sentiment-bearing word flips the label. **Demonstrating that WER and downstream sentiment accuracy decouple at switch points is, by itself, a publishable finding.**

> **Paper tip:** Lead the motivation with the evaluation-validity angle — "WER does not predict sentiment survival" — because that lands on the 2026 frontier (fairness/utility/validity) rather than the stale 2025 "we built a system" framing.

---

## 3. The Data Situation — Your Binding Constraint

**Verdict up front: no single off-the-shelf dataset gives you code-mixed Hindi-English *speech* with *sentiment* labels.** This was the risk flagged earlier and it holds. But the two halves both exist, and there is now at least one multimodal corpus close to the seam, so the bridge is buildable. Three viable data paths:

### Path A — Bridge existing speech + existing sentiment text (lowest effort, recommended start)
Take a **code-switched Hinglish speech corpus**, run candidate ASR models over it, and hand-label sentiment on a **modest, carefully sampled test set**. You only need gold sentiment labels on the evaluation set, not on training data.

Candidate speech sources:
- **HiACC** (2025) — first code-switched Hinglish corpus to include both adults and children; ~5.24 hrs, ~3,318 adult + 1,858 child segments, read + spontaneous, 16 kHz, with transcripts and explicit code-switch pair statistics. Small but clean and switch-rich.
- **IndicVoices** (AI4Bharat, 2024) — ~7,300+ hrs natural/spontaneous speech, 22 languages, *contains monolingual and code-switched speech*; the CoSTA work sourced Hindi-English code-switched material from it. The realistic, at-scale option.
- **Older Hindi-English code-switching corpora** — IITG-HingCoS, MSR Hindi-English, the Phonetically-Balanced Hindi-English corpus, and the small HKUST student-interview set. Useful as supplementary/robustness slices.

### Path B — Multimodal corpus already near the seam
- **CoMuMDR** (2025) — Code-mixed (Hindi-English) **multimodal, multi-domain** corpus with **both audio and transcribed text**, from two-party call-centre conversations, annotated for discourse relations. Not sentiment-labelled out of the box, but it is conversational code-mixed *speech with aligned text*, so adding utterance-level sentiment/emotion annotation to a subset is far cheaper than recording from scratch. Its "imperfect transcription/diarization" is a feature for you — it is naturally noisy, which is the point.

### Path C — Speak an existing sentiment text set (most control, most effort)
Record (or TTS-then-verify) spoken versions of **SentiMix Hinglish** (~20K tweets, 3-class) or the emotion-annotated SentiMix extension (20K instances, Ekman labels). Gives you gold sentiment *for free* and lets you control accent/noise, but introduces read-speech artificiality and recording burden. This is essentially the **ASR-GLUE construction method** (native speakers voice the text under controlled noise) ported to Hinglish — a clean, defensible design if you have recording access.

> **Paper tip:** Start with Path A on HiACC (small, fast, proves the pipeline end-to-end), then scale the headline result on an IndicVoices code-switched slice. Keep Path C as the controlled-noise robustness experiment if time allows. Pre-register the test-set size and sampling so the modest annotation can't be attacked as cherry-picked.

---

## 4. Building Block 1 — ASR Models to Compare (the front end)

Pick 2-4 spanning the paradigm shift, so the comparison itself is current:

| Model | Why include it |
|---|---|
| **IndicConformer-600M** (AI4Bharat, ~early 2026) | Single model, all 22 languages, hybrid CTC+RNN-T. The new baseline. |
| **IndicWhisper / Whisper-large-v3** | Per-language fine-tune era + strong general baseline; the "old SOTA" anchor. |
| **Sarvam audio models** | Indic-built, trained on code-mixed material natively — the interesting case for switch points. |
| **A global frontier speech-LLM** (e.g., Gemini, Meta Omnilingual) | Tests whether frontier scale erases the code-switch penalty. |

Established context to cite: code-switched input raises WER **30-50% relative** vs. monolingual (HiACC and others), so your front end *will* produce the errors your study depends on — you are not manufacturing a non-problem.

> **Paper tip:** Report WER **and** a switch-point-localised error rate (error rate on tokens at/adjacent to language switches), because the whole thesis is that *where* errors fall matters more than how many.

---

## 5. Building Block 2 — Sentiment Models to Compare (the back end)

This is your "LLM vs. fine-tuned encoder" axis. Minimum viable comparison set:

| Family | Representatives |
|---|---|
| **Code-mixed-specific encoders** | HingBERT, HingRoBERTa (beat mBERT on GLUECoS) |
| **General multilingual encoders** | MuRIL, XLM-R, mBERT, IndicBERT |
| **LLMs (zero/few-shot + prompted)** | A frontier general LLM; an Indic LLM (e.g., Sarvam) trained on code-mixed text natively |

Each model is evaluated **twice**: once on the **gold/clean transcript** and once on the **ASR hypothesis**. The gap between those two numbers, per model, *is* the robustness measurement.

> **Paper tip:** Report **macro-F1**, not accuracy — code-mixed sentiment sets are class-imbalanced and the negative/mixed classes are where switch-point errors do their damage. Accuracy will hide exactly the effect you are hunting.

---

## 6. The Core Methodology — Measuring Error Propagation

This is the heart of the paper. The established English-language template (ASR-GLUE; the multimodal audio-textual SLU work that mixes ASR transcripts at controlled 20/40/60/80/100% rates and tracks BERT vs. RoBERTa degradation) ports directly. Adapt it as:

1. **Dual-input evaluation.** For every test utterance, obtain (a) the gold human transcript and (b) each ASR model's hypothesis. Run every sentiment model on both. The clean→ASR accuracy drop is the propagation signal.
2. **Controlled error sweep.** Either use real per-ASR-model error (natural variation across the 2-4 recognizers gives you a WER spectrum for free) or synthetically inject errors at graded rates to draw a clean degradation curve.
3. **Switch-point analysis.** Tag each token with a language-ID / switch-boundary flag (you already have the code-mixed LID tooling from the sentiment topic). Partition errors into switch-adjacent vs. non-switch, and partition sentiment flips by whether the corrupted token was switch-adjacent and/or sentiment-bearing. **This partition is the novel contribution.**
4. **Error-bucket framing.** Following the deliberation-model evaluation style, split results into "utterances with ≥1 ASR error" vs. "error-free," and compare model behaviour on each bucket rather than only on the pooled average.

> **Paper tip:** The single most compelling figure in this paper is a scatter of **WER (x) vs. sentiment macro-F1 retention (y)** per utterance, coloured by whether the error hit a switch point — visually showing the decoupling. Design the experiments to produce that plot.

---

## 7. Metrics

- **ASR side:** WER, CER, plus **switch-point error rate**.
- **Sentiment side:** macro-F1 (primary), accuracy (secondary), per-class F1 (to expose which classes collapse).
- **Propagation (the paper's own metrics):**
  - *Sentiment retention* = macro-F1(ASR hypothesis) / macro-F1(gold transcript), per ASR×sentiment pair.
  - *Flip rate* = fraction of utterances whose predicted label changes between gold and ASR input.
  - *Switch-attributable flip share* = fraction of flips traceable to a switch-adjacent ASR error.
  - *WER–F1 correlation* — report it explicitly; a **low** correlation is your evaluation-validity headline.

---

## 8. Minimal Annotation Plan / Feasibility

To keep the annotation burden bounded (the binding constraint):

- You need gold sentiment **only on the test set**, not on training data — the encoders fine-tune on existing text sentiment corpora (SentiMix etc.); the LLMs need no fine-tuning at all.
- Target a test set on the order of **~500-1,500 utterances** with code-switching present, double-annotated, with inter-annotator agreement (Cohen's/Fleiss' κ) reported.
- Sentiment scheme: start **3-class** (positive/negative/neutral) to align with SentiMix and keep agreement high; optionally add a **mixed/conflicting** class, which is itself a research-relevant category for switch-heavy utterances.
- Gold transcripts: HiACC and CoMuMDR ship with transcripts; for an IndicVoices slice you already have reference transcripts.

**Feasibility verdict: green via Path A.** A small, switch-rich, double-annotated test set over HiACC (or a CoMuMDR subset) is achievable solo and is enough to deliver the headline result. Scale to IndicVoices for robustness.

> **Paper tip:** Pre-commit (in the methods section) to the test-set size and sampling rule before seeing results. With a modest hand-labelled set, the credible criticism is "you picked easy examples" — a pre-registered sampling rule and reported κ neutralizes it.

---

## 9. Risks and Fallbacks

| Risk | Mitigation / Fallback |
|---|---|
| Sentiment-labelled code-mixed speech doesn't exist off-the-shelf | Path A bridge (annotate a modest test set); the annotation is the contribution, not a side cost. |
| HiACC too small for a stable headline number | Scale onto an IndicVoices code-switched slice; use HiACC as the controlled/clean slice. |
| Annotation burden exceeds timeline | Drop to a **single-topic** paper (sentiment LLM-vs-encoder, *or* ASR switch-point analysis). The combined paper's entire value is the pipeline interaction — without joined data there is no reason to combine, so don't ship a thin two-part version. |
| Read-speech artificiality (Path C) | Frame Path C explicitly as the *controlled-noise* condition and pair it with a spontaneous-speech condition (Path A/B) so naturalness is a variable, not a confound. |

---

## 10. Suggested Experimental Arc / Paper Skeleton

1. **Intro / motivation** — WER doesn't predict sentiment survival; the gap at ASR×code-mixed-sentiment.
2. **Related work** — three threads (ASR-robust NLU in English; Hinglish ASR; code-mixed sentiment) and the empty intersection.
3. **Data** — bridge construction, annotation protocol, κ, test-set statistics, CMI / switch-rate stats.
4. **Systems** — the ASR set (§4) and the sentiment set (§5).
5. **Methodology** — dual-input eval, error sweep, switch-point partition, error buckets (§6).
6. **Results** — retention table (ASR×sentiment grid), the WER-vs-retention scatter, switch-attributable flip analysis, LLM-vs-encoder robustness verdict.
7. **Analysis / discussion** — where it breaks, which model is most robust and *why* (phonetic vs. semantic recovery), evaluation-validity argument.
8. **Limitations + release** — release the sentiment-annotated test set; that artifact alone has citation value.

---

## 11. Starting Bibliography (by role)

**Code-switched Hinglish speech (front-end data/models):**
- HiACC: Hinglish adult & children code-switched corpus (2025).
- IndicVoices (Javed et al., 2024) — natural speech, 22 languages, incl. code-switched.
- CoSTA: Code-Switched Speech Translation using Aligned Speech-Text Interleaving (arXiv 2406.10993).
- IndicConformer / AI4Bharat all-22-language ASR (≈2026).

**Multimodal code-mixed speech corpus (bridge candidate):**
- CoMuMDR: Code-mixed Multi-modal Multi-domain corpus for Discourse paRsing in conversations (arXiv 2506.08504, 2025).

**Code-mixed sentiment (back-end data/models):**
- SemEval-2020 Task 9 SentiMix (Hinglish, ~20K, 3-class).
- Emotion-annotated SentiMix extension (20K instances, Ekman emotions) — multitask sentiment+emotion (ScienceDirect, 2022).
- HingBERT / HingRoBERTa; MuRIL; XLM-R; IndicBERT.
- SentMix-3L (Bangla-English-Hindi) — note: GPT-3.5 zero-shot beat transformer baselines (arXiv 2310.18023).

**ASR error propagation / robust SLU (the methodological backbone):**
- ASR-GLUE: a multi-task benchmark for ASR-robust NLU, incl. sentiment, graded noise (arXiv 2108.13048).
- Multimodal Audio-textual Architecture for Robust SLU — controlled ASR-error injection, BERT/RoBERTa degradation (arXiv 2306.06819).
- PhonemeBERT — phonetic-aware representations robust to ASR errors (arXiv 2102.00804).
- Towards ASR Robust SLU through In-Context Learning with Word Confusion Networks (arXiv 2401.02921) — the LLM-robustness angle.
- Deliberation Model for On-Device SLU (arXiv 2204.01893) — the error-bucket evaluation style.

---

*Next step after this document: lock the data path (recommend Path A on HiACC for the pilot), fix the ASR and sentiment comparison sets, and draft the annotation protocol + the methods section so the test-set design is pre-registered before any results exist.*
