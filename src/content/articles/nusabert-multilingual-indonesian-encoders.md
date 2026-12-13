---
title: "NusaBERT: Extending IndoBERT to 13 Indonesian Languages via Vocabulary Expansion"
date: 2025-11-20
description: "How we expanded IndoBERT's vocabulary by 1,511 tokens, ran continued pretraining on 28.4M multilingual documents, and benchmarked NusaBERT across IndoNLU, NusaX, NusaWrites, and code-mixing tasks."
tags: ["Indonesian NLP", "Pretraining", "LazarusNLP", "COLING 2025"]
heroImage: "/images/articles/nusabert-vocab.svg"
heroAlt: "NusaBERT encoder architecture serving Indonesian, Javanese, Sundanese, and regional languages"
---

Indonesia is home to more than **700 living languages and dialects**. While standard Bahasa Indonesia serves as the national lingua franca, most speakers communicate daily in regional languages—such as Javanese (68.2M speakers), Sundanese (32.4M), Madurese (7.8M), Minangkabau (4.9M), or Buginese (4.4M)—often code-mixing them with Indonesian and English.

Yet Indonesian NLP has long been caught between two imperfect options. Monolingual Indonesian encoders like **IndoBERT** perform well on standard Bahasa Indonesia but degrade on regional languages and colloquial code-mixing. Massive multilingual encoders like **mBERT** and **XLM-R** spread capacity across 100+ languages and allocate so little representation to Indonesia's low-resource languages that classical BoW/TF-IDF + Logistic Regression baselines still beat them on NusaWrites.

With the [LazarusNLP](https://huggingface.co/LazarusNLP) team (Wilson Wongso, Steven Limcorn, Ananto Joyoadikusumo, and myself), we built **[NusaBERT](https://aclanthology.org/2025.sealp-1.2/)** (SEALP @ COLING 2025) to close this gap directly. Instead of pretraining from scratch on scarce regional text, we extended `IndoBERT`'s WordPiece vocabulary by **1,511 non-overlapping tokens** (30,521 → 32,032), initialized the new rows from the mean of existing embeddings, and ran **500,000 steps of RoBERTa-style continued pretraining** across **28.4M documents in 13 languages** on a single GPU.

The resulting `NusaBERT-base` (111M) and `NusaBERT-large` (337M) checkpoints consistently improve regional NLU over IndoBERT, with **`NusaBERT-large`** setting new state-of-the-art marks on **NusaX** (82.6% macro-F1), **NusaTranslation**, **NusaParagraph Rhetoric**, and **IndoNLU sequence labeling** (84.09%), while clarifying exactly where neural encoders still trail classical baselines.

## Why Standard Indonesian Encoders Fall Short on Regional Languages

Three structural bottlenecks explain why neither monolingual nor general multilingual encoders handle Indonesia's regional languages well:

1. **Tokenizer fragmentation on regional morphology.** IndoBERT's 30,521-token WordPiece vocabulary was trained exclusively on Bahasa Indonesia. Regional stems and affixes from Javanese, Sundanese, Acehnese, or Banjarese get split into short subword fragments, inflating sequence length and forcing the transformer to reconstruct common local words from character-level pieces.
2. **Diluted capacity in global multilingual models.** XLM-R spreads its 250k vocabulary across 100 languages, leaving Indonesian regional languages heavily underrepresented or absent. On **NusaWrites**, `XLM-R-large` scores 67.42% on NusaParagraph Emotion and 83.05% on NusaParagraph Topic—well behind Logistic Regression (78.23% and 87.67%).
3. **Data scarcity blocks training from scratch.** Even after aggregating open-source web crawls and Wikipedia, Javanese and Sundanese reach roughly a million documents, while Gorontalo, Banyumasan, and Buginese sit under 15,000, and Nias and Tetum under 2,000. Training from random weights forfeits the strong morphosyntactic transfer that Bahasa Indonesia already provides across closely related Malayo-Polynesian languages.

The practical alternative is clear: **preserve IndoBERT's pretrained Indonesian backbone, expand its vocabulary for regional languages, and adapt the full model through multilingual continued pretraining.**

## Expanding IndoBERT's Vocabulary Without Wrecking Existing Representations

Our method builds on **PhayaThaiBERT** (Sriwirote et al., 2023), which adapted Thai WangchanBERTa to handle unassimilated English loanwords. Because Indonesian and its targeted regional languages already share the **Latin alphabet**—unlike Thai, where WangchanBERTa lacked Latin-script subwords—we modified PhayaThaiBERT's approach in two key ways: (1) training a fresh regional WordPiece tokenizer rather than transplanting tokens from XLM-R, and (2) replacing PhayaThaiBERT's multi-stage training schedule with straightforward RoBERTa-style continued pretraining.

### Training a Regional WordPiece Tokenizer (Without CulturaX Indonesian)

Rather than transplanting thousands of non-overlapping tokens from XLM-R (which would bloat the embedding matrix and parameter count), we trained a **new WordPiece tokenizer** modeled on IndoBERT's tokenizer directly on our multilingual regional corpus and merged only the non-overlapping tokens into IndoBERT's vocabulary.

Two design choices drove the final vocabulary:

- **Excluding CulturaX Indonesian from tokenizer training.** Indonesian makes up 84.1% of our 28.4M-document pretraining corpus (`23.9M` documents across CulturaX and Wikipedia, dominated by CulturaX). Including CulturaX Indonesian in tokenizer training would have overwhelmed the regional subword statistics. We excluded CulturaX Indonesian and kept only the much smaller Indonesian Wikipedia subset so genuinely missing Indonesian terms could still appear.
- **Setting the target vocabulary size to 10,000.** Earlier adaptation studies (Csaki et al., 2023; Typhoon) recommended a 5,000-token target. In our preliminary runs, a 5,000-token tokenizer overlapped so heavily with IndoBERT's vocabulary that almost no new tokens remained. Increasing the target to **10,000** produced **1,511 new, non-overlapping tokens**, growing IndoBERT's vocabulary from **30,521 to 32,032** (+4.95%) with minimal parameter overhead (`111M` for base, `337M` for large).

### Initializing New Embeddings Without Destabilizing the Backbone

Appending 1,511 near-zero random rows to a pretrained embedding matrix can distort the output softmax and destabilize pretrained transformer weights early in continued pretraining (Hewitt, 2021, which motivates matching pretrained embedding statistics via the empirical mean and covariance `N(μ, αΣ)`).

Starting from IndoBERT's **phase-one checkpoints** (`IndoBERT-base` and `IndoBERT-large`), we kept the standard BERT architecture unchanged, merged the 1,511 non-overlapping tokens directly into the WordPiece vocabulary (`vocab.txt`—important because `tokenizer.add_tokens()` registers standalone `AddedToken` entries instead of WordPiece `##` continuation subwords), and initialized the new embedding rows from the **mean of the existing word embeddings** (note that in recent Hugging Face `transformers`, `resize_token_embeddings(..., mean_resizing=True)` also supports Hewitt's multivariate-normal initialization out of the box):

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

# After merging the 1,511 non-overlapping WordPiece tokens into vocab.txt
tokenizer = AutoTokenizer.from_pretrained("./nusabert-extended-tokenizer")
model = AutoModelForMaskedLM.from_pretrained("indobenchmark/indobert-large-p1")

old_vocab_size = model.get_input_embeddings().weight.shape[0]
new_vocab_size = len(tokenizer)  # 32,032

# Paper setup: initialize new rows from the mean of existing embeddings
with torch.no_grad():
    old_embeddings = model.get_input_embeddings().weight.data
    mean_embedding = old_embeddings.mean(dim=0)

    model.resize_token_embeddings(new_vocab_size, mean_resizing=False)
    model.get_input_embeddings().weight.data[old_vocab_size:] = mean_embedding
```

This keeps the architecture 100% standard BERT—no custom adapters or modified heads—so the resulting checkpoints remain drop-in replacements for IndoBERT.

## Pretraining Corpora and Continued Pretraining Recipe Across 13 Languages

### Assembling 28.4 Million Documents Across 13 Languages

Using the **NusaCrowd** catalog, we prioritized strictly filtered and deduplicated open-source text from three corpora:

- **CulturaX** (mC4 + OSCAR): Indonesian (`ind`), Javanese (`jav`), Sundanese (`sun`), and Standard Malay (`msa`, spoken in parts of Sumatra and West Kalimantan).
- **Deduplicated Indonesian Wikipedia** (`sabilmakbar/indo_wiki`): adds Acehnese (`ace`), Balinese (`ban`), Banjarese (`bjn`), Banyumasan (`jav` / `map-bms`), Buginese (`bug`), Gorontalo (`gor`), Minangkabau (`min`), Malay (`msa`), Nias (`nia`), Sundanese (`sun`), Tetum (`tet`, spoken in parts of West Timor), and Indonesian.
- **KoPI-NLLB** (`acul3/KoPI-NLLB`): filtered Indonesian subset of NLLB supplementing Wikipedia for Acehnese, Balinese, Banjarese, Javanese, Minangkabau, and Sundanese. Indonesian was deliberately excluded here since CulturaX already covered it heavily.

Across all **13 languages**, the combined corpus totals **28,432,448 documents**, with a >16,000× skew from Indonesian to Tetum:

- **High-volume tier:** Indonesian (`ind`: 23,905,655), Javanese (`jav`: 1,229,867), Sundanese (`sun`: 957,674), Acehnese (`ace`: 805,498), Malay (`msa`: 584,186)
- **Mid-resource tier:** Minangkabau (`min`: 339,181), Banjarese (`bjn`: 306,751), Balinese (`ban`: 264,382)
- **Low-resource Wikipedia-only tail:** Gorontalo (`gor`: 14,514), Banyumasan (`jav`: 11,832), Buginese (`bug`: 9,793), Nias (`nia`: 1,650), Tetum (`tet`: 1,465)

### Single-GPU RoBERTa-Style Continued Pretraining

We deliberately kept continued pretraining straightforward—skipping multi-stage fine-tuning tricks:

- **Preprocessing:** Hold out a random **5%** validation split; tokenize with the 32,032-token extended tokenizer (`[CLS]` / `[SEP]` per document); concatenate batches and pack into fixed **128-token sequences** matching IndoBERT phase one (discarding trailing fragments shorter than 128 tokens).
- **Objective & Optimization:** RoBERTa dynamic **Masked Language Modeling (MLM)** (dropping Next Sentence Prediction) for **500,000 steps** on a **single GPU**, batch size **256**, `AdamW` (`β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, weight decay `0.01`), `bfloat16`, **24,000 warmup steps**, linear decay to zero, and peak learning rate **`3e-4` (base)** / **`3e-5` (large)**.

Both runs converged cleanly: after 500,000 steps, `NusaBERT-base` reached **1.488 eval loss (4.427 PPL)** and `NusaBERT-large` reached **1.327 eval loss (3.769 PPL)**.

## Benchmark Results: Indonesian, Regional, and Multicultural Evaluation

We evaluated NusaBERT on four suites—**IndoNLU**, **NusaX**, **NusaWrites**, and **IndoRobusta-Blend**—matching each benchmark's fine-tuning setup (max sequence length 128 for IndoNLU, NusaX, and NusaTranslation; 512 for NusaParagraph; up to 100 epochs with early stopping at LR `1e-5`/`2e-5` and batch `32`/`16` for sentence/multi-label tasks, and 10 epochs at `2e-5` / batch `16` for token labeling) and comparing directly against published baseline scores.

### Standard Indonesian NLU (IndoNLU)

IndoNLU tests whether multilingual adaptation erodes standard Bahasa Indonesia performance across 5 classification tasks (EmoT, SmSA, CASA, HoASA, WReTE) and 7 sequence labeling tasks (POSP, BaPOS, TermA, KEPS, NERGrit, NERP, FacQA).

| Model | EmoT ↑ | SmSA ↑ | CASA ↑ | HoASA ↑ | WReTE ↑ | **Cls. μ ↑** | POSP ↑ | BaPOS ↑ | NERGrit ↑ | NERP ↑ | **Seq. μ ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mBERT | 67.30 | 84.14 | 72.23 | 84.63 | 84.40 | 78.54 | 91.85 | 83.25 | 75.02 | 69.27 | 76.36 |
| XLM-R-base | 71.15 | 91.39 | 91.71 | 91.57 | 79.95 | 85.15 | 95.16 | 84.64 | 79.09 | 75.03 | 79.76 |
| XLM-R-large | 78.51 | 92.35 | 92.40 | **94.27** | 83.82 | 88.27 | 92.73 | 87.03 | 78.26 | 78.52 | 81.93 |
| IndoBERT-base (p1) | 75.48 | 87.73 | 93.23 | 92.07 | 78.55 | 85.41 | 95.26 | 87.09 | 69.87 | 75.52 | 77.47 |
| IndoBERT-large (p1) | 77.08 | **92.72** | **95.69** | 93.75 | 82.91 | **88.43** | 95.71 | 90.35 | 77.60 | 79.25 | 81.21 |
| **NusaBERT-base** | 76.10 | 87.46 | 91.26 | 89.80 | 76.77 | 84.28 | 95.77 | 96.02 | 72.93 | 82.29 | 79.86 |
| **NusaBERT-large** | 78.90 | 87.36 | 92.13 | 93.18 | 82.64 | 86.84 | **96.89** | **96.76** | **79.86** | **85.12** | **84.09** |

*IndoNLU macro-F1 (%). Cls. μ averages all 5 classification tasks; Seq. μ averages all 7 sequence labeling tasks (including TermA, KEPS, and FacQA). Bold marks the full-benchmark best in Table 1 (`NusaBERT-large` also leads KEPS at 71.53—5 of 7 sequence-labeling tasks; IndoBERT-large p2 leads EmoT at 79.47 and TermA at 92.14; IndoBERT-lite-large p2 leads WReTE at 85.41; XLM-R-large leads FacQA at 74.61).*

The outcome splits sharply by task family: **classification slips 1–2 points** (`−1.13` for base, `−1.59` for large, mainly on aspect-based sentiment tasks CASA/HoASA and a ~5-point drop on SmSA for large), whereas **sequence labeling jumps by 2–3 points** (`+2.39` for base, `+2.88` for large). `NusaBERT-large` reaches **84.09%** (+2.88 over `IndoBERT-large`, with standout gains on `BaPOS`: +6.41 and `NERP`: +5.87), also beating `XLM-R-large` (`81.93%`) by **+2.16** points (`+2.17` unrounded; `+9.73` on `BaPOS`, `+6.60` on `NERP`).

### Regional Sentiment Analysis (NusaX)

**NusaX** benchmarks sentiment analysis across 10 regional Indonesian languages plus Indonesian and English.

| Model | ace ↑ | ban ↑ | bbc ↑ | bjn ↑ | bug ↑ | eng ↑ | ind ↑ | jav ↑ | mad ↑ | min ↑ | nij ↑ | sun ↑ | **μ ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 77.4 | 76.3 | 76.3 | 75.0 | **77.2** | 75.9 | 74.7 | 73.7 | 74.7 | 74.8 | 73.4 | 75.8 | 75.4 |
| SVM | 75.7 | 75.3 | **76.7** | 74.8 | **77.2** | 75.0 | 78.7 | 71.3 | 73.8 | 76.7 | 75.1 | 74.3 | 75.4 |
| mBERT | 72.2 | 70.6 | 69.3 | 70.4 | 68.0 | 84.1 | 78.0 | 73.2 | 67.4 | 74.9 | 70.2 | 74.5 | 72.7 |
| XLM-R-base | 73.9 | 72.8 | 62.3 | 76.6 | 66.6 | 90.8 | 88.4 | 78.9 | 69.7 | 79.1 | 75.0 | 80.1 | 76.2 |
| XLM-R-large | 75.9 | 77.1 | 65.5 | 86.3 | 70.0 | **92.6** | 91.6 | 84.2 | 74.9 | 83.1 | 73.3 | **86.0** | 80.0 |
| IndoNLU IndoBERT-base | 75.4 | 74.8 | 70.0 | 83.1 | 73.9 | 79.5 | 90.0 | 81.7 | 77.8 | 82.5 | 75.8 | 77.5 | 78.5 |
| IndoNLU IndoBERT-large | 76.3 | 79.5 | 74.0 | 83.2 | 70.9 | 87.3 | 90.2 | 85.6 | 77.2 | 82.9 | 75.8 | 77.2 | 80.0 |
| **NusaBERT-base** | 76.5 | 78.7 | 74.0 | 82.4 | 71.6 | 84.1 | 89.7 | 84.1 | 75.6 | 80.8 | 74.9 | 85.2 | 79.8 |
| **NusaBERT-large** | **81.8** | **82.8** | 74.7 | **86.5** | 73.4 | 84.6 | **93.3** | **87.2** | **82.5** | **83.5** | **77.7** | 82.7 | **82.6** |

*NusaX sentiment analysis macro-F1 (%). Baseline results from Winata et al. (2023).*

Both NusaBERT sizes outperform IndoBERT (`+1.3` for base, `+2.6` for large). **`NusaBERT-large` takes the top score on 8 of 12 languages**, boosting both pretrained regional languages (Acehnese `+5.5`, Sundanese `+5.5`, Balinese `+3.3`, Banjarese `+3.3`) and **unseen languages** excluded from pretraining: **Madurese (`mad`: 77.2 → 82.5)** and **Ngaju (`nij`: 75.8 → 77.7)**. Only `XLM-R-large` stays ahead on English and Sundanese, while SVM and Logistic Regression keep the lead on **Buginese (`bug`)** and **Toba Batak (`bbc`)**.

### Multicultural and Extremely Low-Resource NLU (NusaWrites)

**NusaWrites** evaluates 12 underrepresented languages across two contrasting regimes: **NusaTranslation (NusaT)** (social-media sentiment and emotion translated by native speakers, mostly in languages absent from our pretraining mix) and **NusaParagraph (NusaP)** (culturally nuanced paragraphs written natively by human annotators, with far higher lexical and colloquial diversity).

| Model | NusaP Emot. ↑ | NusaP Rhet. ↑ | NusaP Topic ↑ | NusaT Emot. ↑ | NusaT Senti. ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | **78.23** | 45.21 | **87.67** | 56.18 | 74.89 |
| Naive Bayes | 75.51 | 37.73 | 85.06 | 52.70 | 74.89 |
| SVM | 76.36 | 45.44 | 85.86 | 55.08 | 76.04 |
| mBERT | 63.15 | 50.01 | 73.82 | 44.13 | 68.72 |
| XLM-R-base | 59.15 | 49.17 | 71.68 | 47.02 | 68.62 |
| XLM-R-large | 67.42 | 51.57 | 83.05 | 54.84 | 79.06 |
| IndoLEM IndoBERT-base | 66.94 | 51.93 | 84.87 | 52.59 | 69.08 |
| IndoNLU IndoBERT-base | 67.12 | 47.92 | 85.87 | 54.50 | 75.24 |
| IndoNLU IndoBERT-large | 62.65 | 31.75 | 85.41 | 57.80 | 77.40 |
| **NusaBERT-base** | 67.18 | 51.34 | 83.32 | 56.54 | 77.07 |
| **NusaBERT-large** | 71.82 | **53.06** | 85.08 | **61.40** | **79.54** |

*NusaWrites macro-F1 (%) averaged across all languages per task. Baseline results from Cahyawijaya et al. (2023b); classical rows average Bag-of-Words and TF-IDF variants (TF-IDF Logistic Regression alone reaches 79.86% on NusaP Emotion and 89.00% on NusaP Topic).*

On **NusaTranslation**, `NusaBERT-large` is state-of-the-art on both Emotion (**61.40%**, +3.61 unrounded over `IndoBERT-large`) and Sentiment (**79.54%**, +2.14), showing cross-lingual transfer to unseen low-resource languages like Musi (`mui`: 53.22 → 60.06 on Emotion) and Rejang (`rej`: 40.19 → 54.47).

On **NusaParagraph**, `NusaBERT-large` sets a new best on **Rhetorical Mode** (**53.06%**, recovering `+21.30` unrounded over an `IndoBERT-large` baseline that had collapsed to single-digit F1 on Betawi, Batak, and Buginese) and outperforms every neural encoder on **Emotion** (**71.82%**, +9.18 unrounded over `IndoBERT-large`). Yet **Logistic Regression** still tops NusaParagraph Emotion (78.23%) and Topic (87.67%), where NusaBERT slips slightly below IndoBERT (`−2.55` base, `−0.33` large).

### Zero-Shot Code-Mixing Robustness (IndoRobusta-Blend)

Evaluating Indonesian fine-tuned models zero-shot on synthetically code-mixed EmoT and SmSA test sets (`R = 0.4`, mixing `eng`, `jav`, `msa`, `sun`) highlights why both drop (`Δ` accuracy) and raw accuracy matter:

- **SmSA (sentiment):** `NusaBERT-base` has the **smallest accuracy drop** (`Δ` accuracy, lower is better), cutting mean drop from IndoBERT-base's **3.00%** to **1.90%** (lowest drop on English `0.60%`, Javanese `2.80%`, and Sundanese `1.80%`), while `NusaBERT-large` improves over IndoBERT-large (`3.20% → 2.50%`). In raw code-mixed accuracy (Appendix F, Table 17), however, both NusaBERT models (`89.10%` base, `88.50%` large across the 4 code-mixed subsets) still trail `XLM-R-large` (`91.41%`) and `IndoBERT-large` (`91.00%`) because NusaBERT starts lower on clean Indonesian SmSA (`91.00%` vs. `94.20%`).
- **EmoT (emotion):** Both NusaBERT models show larger accuracy drops (`Δ` accuracy) than IndoBERT (`14.03%` base and `10.85%` large vs. `10.19%` and `10.23%`). Yet in raw accuracy (Table 17), `NusaBERT-large` starts from a stronger Indonesian baseline (`78.18%` vs. `75.53%`) and posts the **highest accuracy on EmoT**—both across the 4 code-mixed subsets (**67.33%** vs. `65.89%` for `XLM-R-large` and `65.30%` for `IndoBERT-large`) and in the 5-way Table 17 average including clean Indonesian (**69.50%** vs. `68.37%` and `67.35%`).

Consistent with Adilazuarda et al. (2022), resilience is strongest against Indonesian–English code-mixing, reflecting the prevalence of English loanwords in web and Wikipedia pretraining text.

## What Worked, What Surprised Us, and Open Trade-Offs

### 1. Forgetting vs. Transfer Splits Along Token vs. Sentence Tasks

Rather than causing uniform forgetting on Bahasa Indonesia, continued pretraining produced a clear trade-off: modest drops on IndoNLU sentence classification (−1.13 to −1.59) paired with substantial gains on token-level POS tagging and NER (+2.39 to +2.88). Dynamic MLM over packed 128-token sequences without NSP appears to sharpen fine-grained token representations even as sentence-level classification boundaries shift slightly. Retaining full source-language classification accuracy alongside multilingual transfer remains an open problem.

### 2. Tokenizer Fertility Drops—But New Tokens Are Only Half the Story

To separate vocabulary effects from continued pretraining, we measured each regional dataset's **proportion of new tokens** (`#new tokens / #total tokens`) alongside **tokenizer fertility** (tokens per whitespace-split word; lower is more efficient):

| Dataset | New Token Prop. (%) | IndoBERT Fertility ↓ | NusaBERT Fertility ↓ | Δ vs. IndoBERT-base ↑ | Δ vs. IndoBERT-large ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NusaX | 8.46 | 1.787 | **1.770** | +1.3 | +2.6 |
| NusaT Emotion | 8.21 | 1.924 | **1.910** | +2.04 | +3.61 |
| NusaT Sentiment | 6.83 | 2.150 | 2.150 | +1.83 | +2.14 |
| NusaP Topic | 11.26 | 1.761 | **1.743** | −2.55 | −0.33 |
| NusaP Rhetoric | 11.63 | 1.750 | **1.724** | +3.42 | +21.30 |
| NusaP Emotion | 11.41 | 1.771 | **1.747** | +0.06 | +9.18 |

*Combined tokenizer analysis from Table 4 and Table 11 of the paper (Δ columns reflect unrounded per-language macro-F1 averages from Appendix D).*

Expanding the vocabulary by just **4.95%** accounts for **6.83% to 11.63% of all tokens** across regional benchmarks and reduces fertility on 5 of 6 datasets. Still, token coverage is not the sole driver: NusaT Sentiment improved by ~2 points despite identical fertility (`2.150`), while NusaP Topic regressed slightly despite `11.26%` new tokens and lower fertility (`1.761 → 1.743`). Vocabulary expansion cleans up the input space, but continued MLM pretraining does heavy lifting of its own.

### 3. Scaling Base vs. Large Pays Off Disproportionately

`NusaBERT-large` (337M) benefited far more consistently from multilingual adaptation than `NusaBERT-base` (111M). On NusaX, `NusaBERT-base` gained `+1.3` overall yet regressed on 6 of 12 individual languages vs. `IndoBERT-base` (carrying its average gain mainly via `sun` `+7.7` and `eng` `+4.6`), whereas `NusaBERT-large` improved on **11 of 12** languages (dipping only on English `87.3 → 84.6`) and transferred cleanly to unseen languages (Madurese `+5.3`, Ngaju `+1.9`). On NusaParagraph, the gap was even starker: `+21.30` vs. `+3.42` on Rhetoric and `+9.18` vs. `+0.06` on Emotion. Absorbing 12 regional languages crowds a 111M encoder; the 337M backbone accommodates the extra diversity with far less interference.

### 4. Where Classical Baselines Still Win—and What Comes Next

On languages that are both extremely low-resource and typologically distant from Bahasa Indonesia—such as **Buginese** (only 9,793 Wikipedia docs) and **Toba Batak** on NusaX—SVM and Logistic Regression still beat every transformer. Likewise, on **NusaParagraph**, native-written paragraphs carry colloquial idioms and cultural context poorly represented in Wikipedia and Common Crawl, leaving Logistic Regression ahead on Topic and Emotion.

Bridging that gap requires going beyond conventional web text. Four concrete paths highlighted in the paper are: (1) **bilingual lexicon-based synthetic data** (Wang et al., 2022) paired with small gold corpora, (2) **language adapters and PEFT** (Pfeiffer et al., 2020; Yong et al., 2023) to add new languages without degrading Indonesian classification, (3) **alternative culturally aligned and spoken sources**—such as widely translated texts like the Bible (Wongso et al., 2023) and ASR-transcribed audio for primarily oral languages—and (4) **joint code-mixed fine-tuning** (`IndoRobusta-Shot`) paired with human-curated code-mixing benchmarks.

## Open Weights, Code, and Paper

All NusaBERT checkpoints, tokenizers, and evaluation scripts are openly released by LazarusNLP:

- **Paper (SEALP @ COLING 2025):** [ACL Anthology · 2025.sealp-1.2](https://aclanthology.org/2025.sealp-1.2/)
- **Code & Scripts:** [github.com/LazarusNLP/NusaBERT](https://github.com/LazarusNLP/NusaBERT)
- **Base Checkpoint (111M):** [huggingface.co/LazarusNLP/NusaBERT-base](https://huggingface.co/LazarusNLP/NusaBERT-base)
- **Large Checkpoint (337M):** [huggingface.co/LazarusNLP/NusaBERT-large](https://huggingface.co/LazarusNLP/NusaBERT-large)
- **LazarusNLP Organization:** [huggingface.co/LazarusNLP](https://huggingface.co/LazarusNLP)

Loading `NusaBERT-large` in `transformers` is a drop-in swap for IndoBERT:

```python
from transformers import AutoModel, AutoTokenizer

model_id = "LazarusNLP/NusaBERT-large"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id)

inputs = tokenizer("Sugeng enjang, piye kabare dina iki?", return_tensors="pt")
outputs = model(**inputs)
```

For Indonesian NLU pipelines facing regional text in the wild—especially sequence labeling, sentiment, or emotion tasks across Javanese, Sundanese, Acehnese, Balinese, Minangkabau, and Banjarese—`NusaBERT-large` delivers meaningful multilingual gains at a fraction of the footprint of global multilingual encoders.
