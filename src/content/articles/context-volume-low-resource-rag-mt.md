---
title: "Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource RAG Translation"
date: 2026-06-18
description: "A technical deep dive into our LoResMT @ EACL 2026 paper: how pairing NLLB-200 with high-volume RAG post-editing in Gemini 2.5 Flash recovers out-of-domain Dhao translation from 27.11 to 35.21 chrF++."
tags: ["RAG", "Machine Translation", "Low-Resource NLP", "EACL 2026"]
heroImage: "/images/articles/rag-context-mt.svg"
heroAlt: "Scaling curve illustrating retrieved context volume improving low-resource translation under domain shift"
---

Fine-tuning a neural machine translation (NMT) model on an extremely low-resource language can look deceptively strong on a random validation split. Take **Dhao**, an endangered indigenous language spoken by fewer than 5,000 people on Ndao Island in Eastern Indonesia, with no digital footprint beyond a Bible translation and a single linguistic grammar book. Fine-tuning `NLLB-200-distilled-600M` on the Dhao New Testament (NT) reaches **36.17 chrF++** (`25.19 spBLEU`) on in-domain NT validation verses.

Evaluate that same model on the first 500 verses of Genesis in the Old Testament (OT)—still inside the Bible—and performance collapses to **27.11 chrF++** and **7.66 spBLEU**.

In our LoResMT @ EACL 2026 paper, **[Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via RAG](https://aclanthology.org/2026.loresmt-1.7/)** (originally my MSc thesis at The University of Melbourne with Raphaël Merx and Jey Han Lau), we asked how to recover that domain-shift loss with zero target-domain training data.

Two results stood out:

1. **Hybrid NMT + RAG-LLM post-editing recovers nearly all of the lost chrF++**, lifting out-of-domain Genesis translation from **27.11 to 35.21 chrF++** (`↑ 8.10`) and **7.66 to 19.88 spBLEU** (`↑ 12.22`)—nearly matching the 36.17 in-domain ceiling. This holds even though the LLM (**Gemini 2.5 Flash**) scores only **2.98 spBLEU** translating directly into Dhao.
2. **Context volume (`k`) drives performance far more than the retrieval algorithm.** Across BM25, dense BGE embeddings, ChrF-RAG, and word-level fuzzy matching, scaling up the number of retrieved examples accounts for the bulk of the gain. At their peak configurations, the top three retrievers (Word-Level, ChrF-RAG, BGE) converge within **0.5 chrF++** of each other (`0.41` spread).

## The domain-shift trap in extremely low-resource machine translation

For most of the world's 7,000+ languages, biblical text is the only sizable parallel digital corpus. Translation communities typically prioritize the New Testament first; as of August 2025, **2,574 languages** have a complete NT, whereas only **776** have a complete Old Testament—even though the OT makes up roughly **75% of the Bible** (Wycliffe Global Alliance, 2025).

Many low-resource NLP papers treat "the Bible" as a single religious domain. Moving from NT to OT is actually a sharp domain shift:

- **Source language and genre divergence**: The NT originates in Koine Greek and centers on theological discourse (*Jesus, Christ, Spirit, Disciples, Faith, Peter, Paul*). The OT originates in Hebrew and shifts to historical narrative and genealogy (*Abraham, Covenant, Egypt, Pharaoh, Prophet, Moses, Israel*).
- **A 3x jump in out-of-vocabulary (OOV) rate**: On the English source text (World English Bible), OOV rate relative to the NT training vocabulary jumps from **8.1%** on the in-domain NT validation set to **25.9%** on the OT test set.

Standard domain adaptation assumes a target-domain monolingual corpus for back-translation or continued pre-training. For Dhao, none exists—only the domain-bound NT and a single digitized grammar book.

## Experimental setup: language, corpora, models, and metrics

We constructed a zero-shot domain adaptation benchmark from the only two digital resources available for Dhao (written in Latin script): the *Dhao Alkitab* aligned against the World English Bible (eBible corpus) and *A Grammar of Dhao* (Balukh, 2020).

### Data splits and grammar extraction

- **In-domain (train & validation)**: The complete Dhao NT (**7,644 parallel verses**), split 95% train and 5% validation.
- **Out-of-domain (test)**: The **first 500 verses of Genesis**. We verified zero data leakage: *A Grammar of Dhao* cites examples exclusively from the NT, never Genesis.
- **Supplementary general-domain corpus**: From *A Grammar of Dhao*, we ran a semi-automated extraction pipeline—PDF segmentation, Mathpix OCR to Markdown, structured extraction with Gemini 2.5 Flash, and manual verification—yielding **1,011 parallel sentences** and **2,377 bilingual lexicon entries**.

### Models and metrics

- **Drafting NMT**: `facebook/nllb-200-distilled-600M` fine-tuned on a single NVIDIA A100 (`bfloat16`, SDPA, lr `2e-4`, label smoothing `0.2`, 1,000 warmup steps, effective batch size `64`, max length `400`, beam size `2`, early stopping patience `4`, up to `5,000` max steps for NT-only and `7,000` for NT + Grammar).
- **Post-Editing LLM**: **Gemini 2.5 Flash**, chosen for its long context window and low inference cost when sweeping large `k`.
- **Metrics**: **chrF++** (primary; character + word n-grams, resilient to morphological variation without a Dhao tokenizer) and **spBLEU** (SentencePiece subword BLEU).

### Baseline collapse and the zero-shot "safety net"

Before introducing dynamic retrieval, we benchmarked four static baselines on the Genesis test set:

| Model Configuration | Context | spBLEU | chrF++ | Δ chrF++ vs. NMT (OT) |
| :--- | :--- | :---: | :---: | :---: |
| *In-Domain Reference: NMT (NT val)* | None | *25.19* | *36.17* | — |
| **NMT (NLLB)** | None | 7.66 | 27.11 | baseline |
| **NMT + Grammar** (NT + grammar fine-tune) | None | 7.67 | 26.62 | ↓ 0.49 |
| **LLM Direct** (Gemini 2.5 Flash) | 0-shot | 2.98 | 18.84 | ↓ 8.27 |
| **LLM Direct** (Gemini 2.5 Flash) | 5-shot (fixed NT) | 7.37 | 22.95 | ↓ 4.16 |
| **LLM Post-Edit** (NMT draft → Gemini) | 0-shot | 10.65 | 27.94 | ↑ 0.83 |
| **LLM Post-Edit** (NMT draft → Gemini) | 5-shot (fixed NT) | **12.54** | **29.62** | **↑ 2.51** |

Two findings stood out right away:

1. **Fine-tuning on grammar sentences degraded NMT.** Adding the 1,011 grammar book sentences to NLLB training (`NMT + Grammar`) dropped chrF++ from `27.11` to `26.62`. Pedagogical grammar examples clash with the literary flow of the biblical domain.
2. **A 0-shot LLM with no knowledge of Dhao still improved the NMT draft.** Gemini 2.5 Flash scores just `2.98 spBLEU` on direct translation, yet 0-shot post-editing lifts NMT from `7.66 → 10.65 spBLEU` and `27.11 → 27.94 chrF++` (`12.54 / 29.62` with 5 static NT examples). Even without speaking Dhao, the LLM spots broken NMT outputs like repetition loops and acts as a language-agnostic **safety net**.

## How the hybrid NMT + RAG-LLM pipeline works

The framework separates structural drafting from lexical verification:

```text
               ┌────────────────────────────────────────┐
               │ RAG Corpus (NT + Grammar Book)         │
               │ • 7,644 NT verses + 1,011 grammar sent │
               │ • 2,377 bilingual lexicon entries      │
               └───────────────────┬────────────────────┘
                                   │ Source-side retrieval (English only)
                                   ▼
English (x) ─► NLLB-200 ─► Draft (y_nmt) ─► Prompt + Context ─► Gemini 2.5 Flash ─► Final Dhao
```

Critically, **all retrieval runs strictly on the English source side**. That bypasses the need for any Dhao embedding model or tokenizer: we match the English source verse against the English side of our corpus and inject the paired `(Dhao, English)` examples and glossary entries into the prompt.

The post-editing prompt instructs the LLM to stay conservative—fixing genuine NMT errors rather than re-translating from scratch:

```text
[System]
Dhao is a member of the Sumba-Flores branch of the Malayo-Polynesian language family...
You are an expert Bible translator in Dhao language. Your job is to correct and verify
machine generated bible verses in Dhao language which is translated from the English language.
Only make changes when necessary, ensuring that the post-edited dhao verse is aligned with
the source English verse. When provided with glossary entries or example translations, use
them as reference to help ensure correct translation. You must respond ONLY with the
corrected translation text - no explanations, no reasoning, no additional text.

[User]
Source text (English): {src_text}
Machine translation (Dhao): {pred_text}
Correct the machine translation if necessary:

To help with the translation, here are some example parallel sentences between Dhao and English:
Dhao: [target_example_1]
English translation: [source_example_1]
...

To help with the translation, here is a word list between English and Dhao in the format:
English word (pos tag) -> Dhao word:
• source_word_1 (noun) -> target_word_1
• source_word_2 (verb) -> target_word_2
```

## Main results: why context volume matters more than narrow top-k retrieval

Combining our best parallel sentence retriever (Word-Level Fuzzy Matching at `n = 10`, yielding effective `k ≈ 137`) with the full 2,377-entry dictionary gives our final system on Genesis:

| Configuration (Out-of-Domain Genesis) | spBLEU | chrF++ |
| :--- | :---: | :---: |
| *In-Domain Reference (NT Val, NMT Only)* | *25.19* | *36.17* |
| Baseline (NMT Only — `NLLB-200-distilled-600M`) | 7.66 | 27.11 |
| + Lexicon (Full 2,377-entry Dictionary) | 16.27 (`↑ 8.61`) | 31.32 (`↑ 4.21`) |
| + Sentences (Word-Level Fuzzy, `n = 10`) | 18.93 (`↑ 11.27`) | **35.28** (`↑ 8.17`) |
| + **Combined (Sentences + Full Lexicon)** | **19.88** (`↑ 12.22`) | 35.21 (`↑ 8.10`) |

The bottom two rows highlight a subtle metric trade-off:

- **Retrieved sentences alone** already push chrF++ to **35.28** (`↑ 8.17`), within a point of the in-domain NT reference (`36.17`).
- **Adding the full dictionary** raises **spBLEU by +0.95** (`18.93 → 19.88`), because exact lexical entries fix the 25.9% OOV terms that subword BLEU rewards. Meanwhile, chrF++ dips by `0.07` (`35.28 → 35.21`), suggesting slight syntactic noise once character-level accuracy is already saturated.
- While chrF++ recovers to near in-domain quality, an spBLEU gap remains (`19.88` vs. `25.19`) because Genesis still differs stylistically from the NT even when stems and vocabulary are right.

## Diving into the ablations: scaling `k`, retrieval strategies, and context types

Most RAG systems default to `k = 3` or `5` and tune embedding models. We tested whether low-resource MT follows that pattern or whether context volume dominates.

### Sentence-level vs. word-level retrieval across `k`

We compared four source-side sentence retrieval strategies across the combined corpus:

- **BM25**: Sparse lexical overlap (`k ∈ {5, 10, 20, 40, 60, 80, 100}`).
- **BGE Embeddings**: Dense cosine similarity with `bge-large-en-v1.5` (same `k` sweep).
- **ChrF-RAG**: Adapted from Caswell et al. (2025); iteratively selects sentences with high character n-gram overlap while penalizing n-grams already covered by earlier examples.
- **Word-Level Fuzzy Matching**: Inspired by Tanzer et al. (2024); retrieves the top-`n` parallel sentences *per source word* using `rapidfuzz` normalized Levenshtein similarity (`≥ 0.5`), making total `k` scale dynamically with verse length (`k ≈ n × sentence_length`, `n ∈ {1, 2, 3, 5, 10, 15, 20}`).

| Strategy | Context Size (`k` or `n` / Eff. `k`) | spBLEU | chrF++ |
| :--- | :--- | :---: | :---: |
| **BM25** (Lexical) | `k = 5` → `20` → `60` → **`80` (peak)** → `100` | 14.76 → 16.53 → 17.34 → **17.51** → 17.25 | 31.65 → 33.31 → 33.97 → **34.28** → 34.19 |
| **BGE** (Semantic) | `k = 5` → `20` → `60` → **`100` (peak)** | 15.23 → 16.97 → 18.34 → **18.47** | 31.98 → 33.50 → 34.72 → **34.87** |
| **ChrF-RAG** (Diversity) | `k = 5` → `20` → **`60` (peak)** → `100` | 15.33 → 17.01 → **18.44** → 18.27 | 32.09 → 33.74 → **34.98** → 34.93 |
| **Word-Level Fuzzy** | `n = 1` (`k ≈ 14`) | 15.96 | 32.87 |
| **Word-Level Fuzzy** | `n = 2` (`k ≈ 28`) | 16.94 | 33.64 |
| **Word-Level Fuzzy** | `n = 5` (`k ≈ 70`) | 18.72 | 35.00 |
| **Word-Level Fuzzy** | **`n = 10` (`k ≈ 137`, peak)** | **18.93** | **35.28** |
| **Word-Level Fuzzy** | `n = 15` (`k ≈ 205`) | 18.82 | 35.16 |
| **Word-Level Fuzzy** | `n = 20` (`k ≈ 272`) | 16.90 | 34.22 |

Three clear patterns emerge:

1. **Volume beats algorithm.** Scaling `k` from `5` to `60` adds `+2.32 chrF++` for BM25, `+2.74` for BGE, and `+2.89` for ChrF-RAG (with strong volume correlations across sentence retrievers: BGE `r = +0.920`, ChrF-RAG `r = +0.852`, BM25 `r = +0.844`, vs. Word-Level `r = +0.483` due to post-peak decay). At any fixed `k`, the spread across retrievers is much smaller (`0.43–1.01 chrF++` across all three sentence retrievers, and `≤ 0.73` between BGE and ChrF-RAG).
2. **Optimal performance converges tightly.** At their peaks, Word-Level (`35.28`), ChrF-RAG (`34.98`), and BGE (`34.87`) all sit within **0.41 chrF++** of each other.
3. **Word-level retrieval delays saturation, then degrades.** Sentence-level retrievers plateau around `k ≈ 60–80`. Word-level matching keeps scaling up to `n = 10` (`k ≈ 137`, `35.28 chrF++`) by supplying per-token coverage, before context noise drags performance down at `n = 15` (`35.16`) and `n = 20` (`34.22`, `k ≈ 272`).

### Lexicon retrieval: monotonic scaling up to the full dictionary

Unlike sentence retrieval, lexicon retrieval never plateaued. Sweeping fuzzy per-word dictionary retrieval across 10 settings from `n = 3` (`k ≈ 77`) to `n = 100` (`k ≈ 2,559`) showed strong near-monotonic scaling (`r = +0.919` across the fuzzy sweep, with only a tiny dip from `n = 5` to `n = 10`), peaking when pasting the static **Full Dictionary (2,377 entries)**:

- `n = 3` (`k ≈ 77`): `13.84 spBLEU` / `29.56 chrF++`
- `n = 25` (`k ≈ 640`): `15.19 spBLEU` / `30.25 chrF++`
- `n = 50` (`k ≈ 1,280`): `15.29 spBLEU` / `30.58 chrF++`
- `n = 100` (`k ≈ 2,559`): `16.22 spBLEU` / `30.88 chrF++`
- **Full Dictionary (2,377 entries)**: **`16.27 spBLEU`** / **`31.32 chrF++`**

Why can `n = 100` inject more entries (`~2,559`) than the 2,377-entry full dictionary and still score lower (`30.88` vs. `31.32`)? Per-word fuzzy retrieval surfaces duplicate entries across multiple words in a verse while still missing low-similarity terms, whereas the static Full Dictionary supplies every unique entry cleanly as a cacheable prompt prefix.

### Do you even need a grammar book?

To test whether the framework depends on having a digitized grammar book, we ran Word-Level retrieval (`n = 10`) restricting the corpus to **only the in-domain NT**:

- **Combined corpus (NT + Grammar)**: `35.28 chrF++` / `18.93 spBLEU`
- **NT-only retrieval**: `35.01 chrF++` (`↓ 0.27`) / `18.47 spBLEU` (`↓ 0.46`)

Dropping the grammar book costs only **0.27 chrF++**. Even when a New Testament is the *only* digital resource for a language, high-volume RAG post-editing still recovers almost the entire domain-shift drop.

### Qualitative analysis: the LLM "safety net" in action

Manual inspection of Genesis outputs confirmed three catastrophic NMT failure modes consistently repaired by the RAG post-editor:

| Failure Mode | Source Verse (English) | NMT Draft (`NLLB-200`) | RAG Post-Edit (`Gemini 2.5 Flash`) |
| :--- | :--- | :--- | :--- |
| **Repetition Loop** | *"it rained on the earth forty days and forty nights"* (GEN 7:12) | `Hèia bèli-camèd’a bèli-camèd’a...` *(repeats indefinitely)* | `Èj’i bhori ètu rai èpa nguru lod’o mèu-mèda.` *(correct)* |
| **Entity Hallucination** | *"the lord came down to see the city..."* (GEN 11:5) | `...dhèu aae Daud puru...` *("King David came down...")* | `Lamatua puru nèti dedha mai...` *("The Lord came down...")* |
| **Genealogical Idiom** | *"...after he became the father of peleg"* (GEN 11:17) | `Nèti èèna ka, Eber mamuri toke d’ai... Èle èèna ka, nèti èèna ka, nèti èèna ka...` *(loops)* | `...èli nèngu matana Peleg...` *(recovers idiom `matana`)* |

In Genesis 11:5, *King David* (`dhèu aae Daud`) is frequent in the NT training data, so an uncertain NMT decoder hallucinates him into the Tower of Babel narrative. Cross-checking the English source (`"the lord"`) against retrieved context lets Gemini replace `dhèu aae Daud` with `Lamatua`.

## Limitations, cost/latency trade-offs, and practical lessons

The highest-scoring configuration above is not automatically the best choice for production.

### Efficiency vs. peak accuracy

Word-Level Fuzzy Matching (`n = 10`) tops out at `35.28 chrF++` using **~137 retrieved sentences** per verse and per-token fuzzy string matching. **ChrF-RAG at `k = 60`** hits **34.98 chrF++**—**99% of peak quality** with less than half as many retrieved examples (`60` vs. `~137`). If latency or indexing speed matters more, **BGE embeddings** (`34.72` at `k = 60`, `34.87` at `k = 100`) or a **BM25** inverted index (`34.28` at `k = 80`) avoid brute-force scoring at negligible quality cost (note that these trade-offs compare retrieved example counts rather than benchmarked wall-clock latency or API billing).

### Three practical lessons

1. **Scale context volume first, optimize retrieval second.** Push `k` into the `60–100` band before agonizing over retriever choice; then pick the fastest algorithm that fits your latency and token budget.
2. **Keep grammar books and dictionaries in RAG, not fine-tuning.** Mixing grammar examples into NMT training hurt chrF++ (`27.11 → 26.62`). Keeping them external lets the LLM pull exact terms on demand without polluting NMT style.
3. **Always evaluate on document-level out-of-domain holdouts.** Random splits inside a Bible corpus mask brittleness. Holding out a distinct book or Testament exposes real domain shift even when you only have one corpus.

### Limitations

- **Single language pair and shift**: All experiments covered English → Dhao across NT → OT. Validating on other language families, non-Latin scripts, and religious-to-secular shifts (e.g., news or health) remains open work.
- **Imperfect sentence + lexicon synergy**: Combining the full 2,377-entry dictionary with ~137 sentences boosted spBLEU (`18.93 → 19.88`) but nudged chrF++ down (`35.28 → 35.21`). Pairing retrieved sentences with a *filtered* lexicon subset is a promising way to cut prompt noise.
- **Human evaluation remains essential**: Our results rely on automatic metrics (`chrF++`, `spBLEU`) and manual failure-mode inspection rather than a formal native-speaker human evaluation. Both NMT and LLMs can still hallucinate; for indigenous or religious texts, automated outputs should assist—never replace—native-speaker translators.

## Paper and citation

The full paper, complete ablation tables, prompt templates, and training details are published in the ACL Anthology:

- **Paper**: [Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via RAG](https://aclanthology.org/2026.loresmt-1.7/) — *LoResMT 2026 @ EACL 2026*, pp. 87–101 (March 28, 2026).
- **Authors**: David Samuel Setiawan, Raphaël Merx, Jey Han Lau (The University of Melbourne).

```bibtex
@inproceedings{setiawan-etal-2026-context,
    title = "Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via {RAG}",
    author = "Setiawan, David Samuel and Merx, Rapha{\"e}l and Lau, Jey Han",
    booktitle = "Proceedings for the Ninth Workshop on Technologies for Machine Translation of Low Resource Languages ({L}o{R}es{MT} 2026)",
    month = mar,
    year = "2026",
    address = "Rabat, Morocco",
    pages = "87--101",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.loresmt-1.7/"
}
```
