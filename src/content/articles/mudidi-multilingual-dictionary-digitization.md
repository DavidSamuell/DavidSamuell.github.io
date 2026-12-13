---
title: "MUDIDI: Digitizing Multilingual Dictionaries with Two-Stage Language Models"
date: 2026-10-15
description: "A technical deep dive into our EMNLP 2026 framework and 30-dictionary benchmark showing why decoupling faithful transcription from SIL Toolbox MDF parsing dramatically improves multilingual dictionary digitization."
tags: ["Low-Resource NLP", "Document AI", "EMNLP 2026"]
heroImage: "/images/articles/mudidi-pipeline.svg"
heroAlt: "MUDIDI two-stage framework diagram: scanned dictionary pages to Stage 1 transcription to Stage 2 SIL Toolbox MDF structuring"
featured: true
---

"How many words for snow does the Chukchi language have? How many of them share the same stem?" Linguists and cognitive scientists have debated that question since Whorf (1940), yet answering it systematically is still hard for a practical reason: most 19th- and 20th-century dictionaries only exist as page scans. Fieldwork archives such as PARADISEC and ELAR hold decades of lexical records, while languages disappear at a rate of roughly one every two weeks—with half projected to be severely endangered or extinct by the end of the century (United Nations, 2019).

In our EMNLP 2026 main-conference paper, **[MUDIDI: A Two-Stage Framework for Multilingual Dictionary Digitization with Language Models](https://aclanthology.org/2026.emnlp-main.2501/)**, we test how well modern OCR engines, specialized document VLMs, and general-purpose LLMs convert scanned multilingual dictionaries into structured, machine-readable lexicons.

### TL;DR — Key Findings

- **Decoupling transcription from parsing works.** Splitting digitization into **Stage 1** (faithful line-by-line transcription preserving `<b>`/`<i>` markup and reading order) and **Stage 2** (two-pass parsing into SIL Toolbox MDF) isolates visual OCR errors from schema parsing errors and lets you pair a cheap model for Stage 1 with a reasoning model for Stage 2.
- **General-purpose LLMs beat specialized OCR by 4×–6.5× on character error.** Across 30 dictionaries spanning 20 scripts, **Gemini 3 Flash** (with an alphabet list) reaches **0.04 GCER**, **0.12 WER**, and **0.80 Markup F1**, versus **0.26 GCER**, **0.44 WER**, and **0.00 Markup F1** for **Mathpix**—the strongest conventional OCR baseline.
- **Entry detection is near-ceiling; MDF field assignment is the separator.** On gold transcripts across 10 dictionaries, frontier LLMs reach **0.98–1.00 Entry F1**, while **MDF Field F1** spans **0.78–0.88**, peaking when **Gemini 3.1 Pro** receives both the dictionary's introduction pages and the official SIL MDF manual (with 4 of 10 dictionaries already reaching **1.000** under their best model).
- **Reviewing one JSON schema beats editing hundreds of pages.** Across five imperfect Stage 2 dictionaries (evaluated under each book's best model/config), replacing inferred Pass 1 `parse-rules` with human-validated rules lifts macro MDF Field F1 from **0.88 to 0.92** (+4 points; up to +11 points on Evenki–Russian).
- **Cost is practical for full volumes.** Pairing Gemini 3 Flash for Stage 1 (**$0.005/page**) with Gemini 3.1 Pro for Stage 2 (**$0.085/page**) puts full digitization near **$0.09/page** (~$45 for a 500-page dictionary).

---

## 1. Why Print Dictionaries Break Standard OCR

Benchmarks like OCRBench, OmniDocBench, and Real5-OmniDocBench show fast progress on receipts, papers, and tables. Scanned multilingual dictionaries combine four failure triggers on every page:

- **Mixed scripts and directions on one line:** Right-to-left Hebrew or Arabic headwords alongside left-to-right English or Turkish glosses, or Devanagari beside Latin phonetics.
- **Rare glyphs and obsolete orthographies:** IPA letters (`ʔ`, tone bars `˩ ɕ ˧`), 19th-century Cyrillic or Arabic adaptations, and stacked diacritics.
- **Typography as schema:** Bold usually marks headwords and run-on subentries; italics mark parts of speech or usage notes; hanging indents separate nested subentries from new records.
- **Book-specific conventions:** Roman numerals for homonyms, semicolons vs. commas separating senses, hyphenated wraps across narrow 2- or 3-column layouts, and abbreviation keys buried in the front matter.

Asking a VLM to jump straight from scan to structured MDF mixes character recognition failures with schema interpretation failures, making systematic debugging nearly impossible.

---

## 2. The 30-Dictionary Benchmark

We built the first highly multilingual dictionary digitization benchmark from **30 public-domain dictionaries** (mostly 19th- and early 20th-century editions from HathiTrust, verified for no data contamination). The benchmark spans **17 language families** and **20 Unicode scripts**, focusing on lower-resource source languages translated into higher-resource targets (`J20 = 0` for many languages; EGIDS up to `10`):

- **Non-Latin & complex scripts:** Assyrian (Cuneiform + Latin), Bengali, Chukchi (extended Cyrillic), Circassian/Adyghe (1854 Arabic + Latin), Evenki (extended Cyrillic), Georgian, Gojri (Devanagari + Latin), Greek, Gujarati, Japanese (Katakana + Kanji + Latin), Kashmiri (Arabic + Latin), Khmer, Malay (1801 Arabic Jawi + Latin), Na/Mosuo (IPA + Latin), Punjabi (Gurmukhi + Latin), Sanskrit (Devanagari), Syriac (Syriac) and Vernacular Syriac (Syriac + extended Latin), Telugu, Thai (Thai + 1964 tone-marked Cyrillic), and Yiddish (Hebrew).
- **Extended-Latin orthographies:** Canala (Xârâcùù), Chepang, Efik, Iñupiatun Eskimo, Nahuatl, Reel (extended Latin + IPA), Ritharngu, Shilluk, and Tiri (Grand Couli).
- **Layouts & size:** 1-, 2-, and 3-column layouts (2,117 to 10,194 graphemes per 3-page sample).

We built gold references using a silver-draft-then-expert-review process:

1. **Stage 1 (90 pages — 3 random content pages per dictionary):** Silver transcripts generated by Gemini Flash (given the PDF page and source alphabet) were validated line by line by a language expert in Label Studio. Canonical reading order is **column-major** for standard multi-column layouts, and **row-wise** when a single entry spans columns (headword left, gloss right).
2. **Stage 2 (10 diverse dictionaries — 1 page each, 80–273 MDF fields/page):** Covering *Chukchi–Russian, Circassian–English–Turkish, Efik–English, Evenki–Russian, Greek–English, Iñupiatun Eskimo–English, Kashmiri–English, Na–English–Chinese–French, Nahuatl–French,* and *Tiri–English*. Silver MDF drafts from Gemini 3.1 Pro were independently corrected by **two MDF-trained annotators** (**Cohen's kappa = 0.99**) before resolving disagreements. We also collected each dictionary's **introduction pages** for context-injection experiments.

---

## 3. How MUDIDI Works: Two Stages, Three Passes

MUDIDI decouples **Stage 1 (faithful page transcription)** from **Stage 2 (two-pass parsing into SIL Toolbox MDF)**.

### Stage 1: Faithful Page Transcription

Stage 1 performs *vanilla OCR with lightweight markup*. Given a page image (plus an optional source alphabet or OCR hint), the model outputs ordered `header`, `lines`, and `footer` lists with `<b>...</b>` and `<i>...</i>` tags—without rejoining hyphenated lines, fixing typos, or assigning dictionary fields.

Below is an excerpt from the gold Stage 1 transcript of **Chukchi–Russian** (Figure 1, p. 2 of the paper):

```html
<b>апԓёратвака</b> че́рез не́которое вре́мя, немно́го
погодя́
<b>аркычеты</b> накло́нно, пока́то; <b>аркычеты ва-</b>
<b>ԓьын</b> накло́нный, пока́тый
<b>аркычыткок</b> кача́ться <i>(о ло́дке, самолёте)</i>
<b>армагты</b> си́льно; <b>армагты ваԓьын</b> си́льный;
<b>армаԓтатгыргын</b> побе́да; превосхо́дство
<b>аройвыԓьын</b> 1. мо́щный; 2. богаты́рь
```

Note what Stage 1 preserves: the extended Cyrillic letter `ԓ`, Russian stress marks, the split hyphenation (`аркычеты ва-` / `ԓьын`), bold headwords/subentries, and the italicized parenthetical usage note `(о ло́дке, самолёте)`.

### Stage 2: Two-Pass SIL Toolbox MDF Parsing

SIL's **Multi-Dictionary Formatter (MDF)** represents each entry as backslash-coded lines (`\lx` headword, `\hm` homonym number, `\va` variant, `\se` subentry, `\sn` sense number, `\ps` part of speech, `\ge`/`\gn` gloss, `\ue`/`\un` usage note, `\xv`/`\xe` example). Stage 2 runs in two passes:

- **Pass 1 (once per dictionary):** An LLM reads the introduction pages plus one sample page (image + Stage 1 transcript) and outputs a `parse-rules` JSON capturing the markers used, entry-boundary rules, and abbreviations:

```json
{
  "markers": [
    {"marker": "lx", "description": "headword / lexeme (vernacular Chukchi lemma)"},
    {"marker": "se", "description": "subentry (derived form or phrase bolded within the main entry)"},
    {"marker": "sn", "description": "sense number (Arabic numerals marking multiple meanings)"},
    {"marker": "gn", "description": "Russian gloss / translation"},
    {"marker": "un", "description": "usage note or restriction (parenthetical Russian context in italics)"}
  ],
  "rules": [
    "Numbered senses: One \\lx, followed by \\sn 1, \\gn ..., \\sn 2, \\gn ...",
    "Sub-entries: Run-on \\se sub-lemma followed by \\gn ... inside the same record block, separated by a semicolon.",
    "Usage notes: Parenthetical italicized Russian context goes into \\un."
  ],
  "abbreviations": {"мн.": "множественное число", "перен.": "переносное (значение)"}
}
```

- **Pass 2 (once per page):** Given the `parse-rules`, Stage 1 transcript, original page image (for visual cues like hanging indents and column breaks), and optionally the introduction pages and SIL MDF manual, the LLM outputs blank-line-delimited MDF blocks. The Stage 1 transcript stays **authoritative for every character**—Pass 2 may only strip `<b>`/`<i>`, rejoin hyphenated wraps, normalize `\sn`/`\hm` to integers, and split/merge fields:

```text
\lx апԓёратвака
\gn че́рез не́которое вре́мя, немно́го погодя́

\lx аркычеты
\gn накло́нно, пока́то
\se аркычеты ваԓьын
\gn накло́нный, пока́тый

\lx аркычыткок
\gn кача́ться
\un о ло́дке, самолёте

\lx аройвыԓьын
\sn 1
\gn мо́щный
\sn 2
\gn богаты́рь
```

### Evaluation Metrics

Stage 1 aligns predicted and gold lines using OmniDocBench's `quick_match` + Hungarian matching (so harmless line splits don't inflate character error), then scores **TextEdit ↓** (mean normalised grapheme edit distance), **GCER ↓** (Unicode grapheme-cluster CER), **WER ↓**, **Markup F1 ↑** (pooled `<b>`/`<i>` F1 on matched words), and **ReadOrderEdit (`Order`) ↓** (0.00 = exact canonical order).

Stage 2 normalises blank-line MDF blocks (Unicode NFC, collapsed whitespace) and scores **Entry F1 ↑** (entry alignment at ≥ 0.6 similarity), **MDF Field F1 ↑** (field-line alignment at ≥ 0.7 similarity, treating equivalent markers like `\ge`/`\de` as matches), and **ReadOrderEdit (`ROE`) ↓**.

---

## 4. Stage 1 Results: LLMs vs. Specialized OCR

We compared four specialized OCR systems (**GLM-OCR**, **Mathpix**, **MinerU2.5-Pro**, **PaddleOCR-VL-1.5**), one open-weight VLM (**Qwen3-VL-235B-A22B-Instruct**), and four general-purpose LLMs (**Claude Opus 4.7**, **GPT-5.5**, **Gemini 3 Flash**, **Gemini 3.1 Pro**), toggling the source-language alphabet list (`A`) on every promptable system.

| Model | Alphabet (`A`) | TextEdit ↓ | GCER ↓ | WER ↓ | Markup F1 ↑ | Order ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Specialized OCR Systems* | | | | | | |
| GLM-OCR | — | 0.38 | 0.42 | 0.53 | 0.02 | 0.43 |
| GLM-OCR | ✓ | 0.55 | 0.86 | 0.97 | 0.00 | 0.49 |
| Mathpix | — | 0.32 | 0.26 | 0.44 | 0.00 | 0.43 |
| MinerU2.5-Pro | — | 0.29 | 0.56 | 0.67 | 0.00 | 0.35 |
| PaddleOCR-VL-1.5 | — | 0.36 | 0.42 | 0.52 | 0.00 | 0.42 |
| *Open-Weight VLM* | | | | | | |
| Qwen3-VL-235B | — | 0.11 | 0.12 | 0.21 | 0.01 | 0.13 |
| Qwen3-VL-235B | ✓ | 0.11 | 0.14 | 0.23 | 0.01 | 0.15 |
| *General-Purpose LLMs* | | | | | | |
| Claude Opus 4.7 | — | 0.06 | 0.07 | 0.14 | 0.71 | 0.11 |
| Claude Opus 4.7 | ✓ | 0.07 | 0.07 | 0.15 | 0.72 | 0.12 |
| GPT-5.5 | — | 0.06 | 0.06 | 0.15 | 0.60 | **0.02** |
| GPT-5.5 | ✓ | 0.06 | 0.05 | 0.15 | 0.63 | 0.02 |
| Gemini 3 Flash | — | 0.05 | 0.06 | 0.12 | 0.80 | 0.04 |
| Gemini 3 Flash | ✓ | 0.04 | **0.04** | **0.12** | **0.80** | 0.05 |
| Gemini 3.1 Pro | — | 0.04 | 0.05 | 0.12 | 0.77 | 0.03 |
| Gemini 3.1 Pro | ✓ | **0.04** | 0.05 | 0.12 | 0.80 | 0.04 |

*Bold marks the single best unrounded score per column in Table 1 of the paper.*

Three findings stand out immediately:

1. **4×–6.5× lower character error.** General-purpose LLMs land at **0.04–0.07 GCER**, compared to **0.26** for Mathpix and **0.42–0.56** for open-weight OCR engines (without alphabet; GLM-OCR + alphabet degrades to `0.86`).
2. **Markup and column order separate LLMs from everything else.** Specialized OCR systems score **0.00–0.02 Markup F1** and **0.35–0.49 Order**. Even Qwen3-VL-235B—solid on text at **0.12 GCER**—drops formatting (**0.01 Markup F1**). Gemini hits **0.80 Markup F1**, while GPT-5.5 (bare) leads reading order at **0.02**.
3. **Gemini 3 Flash matches or beats Gemini 3.1 Pro on GCER, WER, and Markup F1** (**0.04 GCER, 0.12 WER, 0.80 Markup F1**)—trailing slightly on unrounded TextEdit and ReadOrderEdit (`0.04–0.05` vs. `0.03–0.04`)—at roughly **9× lower cost** per page.

### Script-Level Performance

Because high-resource glosses (English, French, Chinese) score near **0.00–0.03 GCER** for most LLMs (up to `0.06` for GPT-5.5 on French without alphabet), we also tagged tokens by language-script pair. **Gemini wins all three text metrics on 16 of 20 scripts**, while **Claude Opus 4.7 wins on Arabic, Latin, and Thai**:

- **Where LLMs rescue complete OCR failure:** On **Khmer**, **Punjabi (Gurmukhi)**, **Telugu**, and **Gujarati**, OCR engines largely collapse (**0.97–2.40 GCER**; `0.85–1.01` TextEdit, except Mathpix at `0.15` GCER on Gujarati). Gemini 3.1 Pro + alphabet reaches **0.08 GCER** on Khmer and Gurmukhi, and **0.04** on Gujarati and Telugu. On **Na–IPA**, OCR engines sit at **0.73–0.84 GCER** without alphabet (GLM-OCR + alphabet blows up to `4.00`), while Gemini 3.1 Pro (without alphabet) hits **0.00 GCER / 0.01 WER**.
- **Scripts that still break:**
  - *Assyrian Cuneiform:* OCR engines and Qwen3-VL-235B score **≥ 1.00 GCER** (`1.00` without alphabet; Qwen3-VL + alphabet jumps to `4.86`); best LLMs reach **0.70 GCER / 0.75 WER** (Flash + alphabet) and **0.63 GCER / 0.82 WER** (Pro + alphabet).
  - *Syriac & Vernacular Syriac:* OCR engines score **≥ 1.00 GCER** (`2.41` for GLM-OCR + alphabet on Vernacular Syriac); best LLMs reach **0.54 GCER** (Pro + alphabet) and **0.49 GCER** (Claude Opus 4.7 + alphabet).
  - *Historical Arabic & obsolete Cyrillic:* **Circassian–Arabic** (1854, pre-Cyrillic) peaks at **0.48 GCER** (Claude Opus 4.7); **Kashmiri–Arabic** peaks at **0.31 GCER** (GPT-5.5 + alphabet) vs. **1.00** for OCR engines. In **Thai–Russian** (1964), models read Thai at **0.02 GCER** but only **0.29 GCER** on the obsolete tone-marked Cyrillic transcription.

---

## 5. Stage 2 Results and What Actually Moves the Needle

For Stage 2, we evaluated **Gemini 3.1 Pro**, **Claude Opus 4.7**, **GPT-5.5** (extended reasoning enabled), and **Qwen3-VL-235B** on gold Stage 1 transcripts across all 10 dictionaries, ablating the dictionary's **introduction pages (`Intro`)** and the **SIL MDF Reference Manual (`MDF`)**.

| Model | Intro | MDF Manual | Entry F1 ↑ | MDF Field F1 ↑ | ROE ↓ |
| --- | :---: | :---: | :---: | :---: | :---: |
| *Open-Weight VLM* | | | | | |
| Qwen3-VL-235B | — | — | 0.90 | 0.58 | 0.20 |
| Qwen3-VL-235B | ✓ | — | 0.92 | 0.61 | 0.13 |
| Qwen3-VL-235B | — | ✓ | 0.88 | 0.59 | 0.24 |
| Qwen3-VL-235B | ✓ | ✓ | 0.92 | 0.65 | 0.13 |
| *General-Purpose LLMs* | | | | | |
| Claude Opus 4.7 | — | — | 0.99 | 0.80 | 0.02 |
| Claude Opus 4.7 | ✓ | — | **1.00** | 0.79 | **0.00** |
| Claude Opus 4.7 | — | ✓ | **1.00** | 0.84 | **0.00** |
| Claude Opus 4.7 | ✓ | ✓ | 0.99 | 0.78 | 0.01 |
| GPT-5.5 | — | — | **1.00** | 0.78 | **0.00** |
| GPT-5.5 | ✓ | — | 0.99 | 0.81 | 0.01 |
| GPT-5.5 | — | ✓ | **1.00** | 0.81 | **0.00** |
| GPT-5.5 | ✓ | ✓ | **1.00** | 0.80 | 0.01 |
| Gemini 3.1 Pro | — | — | 0.98 | 0.78 | 0.03 |
| Gemini 3.1 Pro | ✓ | — | 0.99 | 0.83 | 0.02 |
| Gemini 3.1 Pro | — | ✓ | 0.99 | 0.83 | 0.02 |
| Gemini 3.1 Pro | ✓ | ✓ | 0.99 | **0.88** | 0.01 |

### Five Takeaways From Our Ablations

1. **Auxiliary docs stack cleanly on Gemini, less predictably on Claude and GPT—and book difficulty varies widely.** Without extra docs, all three frontier models sit at **0.78–0.80 MDF F1**. Adding `Intro` (+5) and `MDF` (+5) stacks cleanly on **Gemini 3.1 Pro** to **0.88 MDF F1** (+10 points). **Claude Opus 4.7** peaks at **0.84** with the MDF manual alone and drops to **0.78** with both; **GPT-5.5** peaks at **0.81** with either input alone. Per-book scores (Tables 22–23) show 4 of 10 dictionaries already hit **1.000 MDF Field F1** under their best model (Chukchi, Circassian, Greek, Iñupiatun Eskimo), while the hardest books—**Evenki** (`0.53–0.80`) and **Nahuatl** (`0.54–0.80`)—account for most remaining errors.
2. **Stage 1 alphabet lists and Mathpix hints have real downside risk.** Alphabet lists help specific scripts sharply (Chukchi Cyrillic: **0.06 → 0.02** on Flash; Syriac: **0.82 → 0.54** on Pro), but slightly worsen aggregate reading order on every model and can backfire (Kashmiri–Arabic on Pro regressed from **0.32 to 0.76**; GLM-OCR collapsed from **0.42 to 0.86**). Adding raw **Mathpix** hints to Gemini 3.1 Pro + alphabet nudges aggregate GCER (**0.045 → 0.043**) and WER (**0.122 → 0.112**) down while hurting Markup F1 (**0.800 → 0.784**), with sharp per-book swings—rescuing Kashmiri (**0.258 → 0.068 GCER**) while anchoring Circassian to OCR errors (**0.316 → 0.483 GCER**, Order **0.000 → 0.360**).
3. **Human review of Pass 1 `parse-rules` gives the best ROI.** In a diagnostic on five imperfect dictionaries (Evenki, Kashmiri, Na, Tiri, Nahuatl; excluding Efik), replacing inferred Pass 1 JSON with human-validated rules under each dictionary's best-performing model/config (Claude Opus 4.7 +MDF for Evenki, GPT-5.5 +Intro+MDF for Nahuatl, Gemini 3.1 Pro for Kashmiri/Na/Tiri) raised their 5-book macro MDF Field F1 from **0.88 to 0.92** (+4 points)—led by **Evenki** (**0.80 → 0.91**), **Kashmiri** (**0.87 → 0.95**), and **Nahuatl** (**0.80 → 0.88**), while Na (**0.97 → 0.94**) and Tiri (**0.96 → 0.91**) dipped slightly. Reviewing one JSON file takes minutes instead of editing hundreds of pages.
4. **Inline `<b>`/`<i>` markup helps Gemini strongly, but not every model.** Stripping bold/italic tags from gold Stage 1 input (keeping Intro, MDF, and the page image) dropped **Gemini 3.1 Pro** by 9 points (**0.88 → 0.79 MDF F1**, ROE **0.01 → 0.04**), whereas **Claude Opus 4.7** (**0.78 → 0.82**) and **GPT-5.5** (**0.80 → 0.83**) edged up slightly (why Claude and GPT improve without inline markup remains an open question, as we did not ablate removing the page image).
5. **Same-model end-to-end runs stay viable—with one surprise on `+Intro`.** Feeding each model's *own predicted Stage 1 text* into Stage 2 (Table 25; same-model S1→S2 rather than Flash→Pro) yields **0.99 Entry F1 / 0.82 MDF F1 / 0.02 ROE** for **Gemini 3.1 Pro (+MDF)** and **0.99 / 0.80 / 0.01** for **GPT-5.5 (+Intro)**. Notably, `Gemini 3.1 Pro (+Intro +MDF)` drops 10 points end-to-end (**0.88 → 0.78**), making `+MDF` alone stronger than `+Intro +MDF` on noisy transcripts, while bare **Qwen3-VL-235B** actually *improves* on its own Stage 1 output (**0.90 → 0.96** Entry F1, **0.58 → 0.65** MDF F1, **0.20 → 0.09** ROE).

### End-to-End Cost per Page

Table 27 summarizes API costs per page (bare Stage 1 + full-context Stage 2):

| Model | Tier | Stage 1 ($/page) | Stage 2 ($/page) | Total ($/page) |
| --- | --- | :---: | :---: | :---: |
| MinerU2.5-Pro / PaddleOCR-VL-1.5 / GLM-OCR | Free / Open-Weight | $0 | — | **$0** |
| Qwen3-VL-235B | Budget | $0.002 | $0.005 | **~$0.007** |
| Gemini 3 Flash | Budget | $0.005 | — | **$0.005** *(S1 only)* |
| Mathpix-OCR | Budget | $0.005 | — | **$0.005** *(S1 only)* |
| Gemini 3.1 Pro | Premium | $0.047 | $0.085 | **~$0.132** |
| Claude Opus 4.7 | Premium | $0.070 | $0.259 | **~$0.329** |
| GPT-5.5 | Premium | $0.069 | $1.566 | **~$1.635** |

Because the stages are decoupled, pairing **Gemini 3 Flash** for Stage 1 (**$0.005/page**) with **Gemini 3.1 Pro** for Stage 2 (**$0.085/page**) brings total cost to **~$0.09/page**—over 18× cheaper than GPT-5.5 (**$1.635/page**) and over 3.5× cheaper than Claude Opus 4.7 (**$0.329/page**).

---

## 6. Error Analysis: Systematic Failure Modes and Limitations

During expert annotation, we found two distinct kinds of remaining Stage 1 errors: some are *stochastic* (changing or disappearing across repeated runs), while the most costly ones are *systematic*—models apply consistent, repeatable rules across dozens of entries, which is risky if unchecked but easy to patch once spotted.

### Failure Mode 1: Schema Priors Overriding Visual Order (Yiddish–English)

In **Yiddish–English**, the English gloss appears on the *left* and the right-to-left Hebrew headword sits on the *right*:

```text
Gold (visual order):          1) to finish praying; 2) to va. אָבבעטען
Gemini 3.1 Pro (no alphabet): אָבּבּעטען va. 1) to finish praying; 2) to
```

The model reads the Hebrew headword, then silently flips the line into conventional headword-first order. Fix: add a prompt rule specifying visual left-to-right line preservation and forbidding headword–gloss reordering.

### Failure Mode 2: Confusable Glyph Collapse (Chepang–English)

Across three **Chepang–English** pages, the gold text contains **272 occurrences** of the IPA glottal stop `ʔ` (`U+0294`). Gemini 3 Flash (without alphabet) emits **zero** occurrences of `ʔ`, replacing every single one with ASCII `?` (`U+003F`):

```text
Gold:                         -coʔ.caŋ   ʔuʔ.dhən.ʔi
Gemini 3 Flash (no alphabet): -co?.caŋ   ?u?.dhən.?i
```

Even supplying the alphabet list alone does not reliably stop this substitution. Adding an explicit confusable-character rule telling the model that `ʔ` (`U+0294`) is a valid IPA letter distinct from `?` (`U+003F`) and validating on one sample page catches and eliminates the error before scaling up.

### Open Limitations and Governance

- **Scope & multimodal gaps:** Important scripts (Ethiopic, Hangul, traditional Mongolian, Tamil, Malayalam, Kannada) are not yet covered, and evaluation uses 3 pages/dictionary in Stage 1 and 1 page in Stage 2 rather than book-length runs. Alphabet lists were also provided purely as text strings rather than glyph images or image–text word pairs—likely limiting their benefit on unfamiliar scripts like Cuneiform, Syriac, and Kashmiri–Arabic. Finally, we have not yet ablated removing the page image from Stage 2 or compared against a single-stage image-to-MDF baseline.
- **Data governance & ICIP:** Historical dictionaries may contain culturally restricted knowledge or colonial-era provenance. Work on Indigenous languages should balance **FAIR** with **CARE** principles for Indigenous Data Governance—respecting Indigenous Cultural and Intellectual Property (ICIP), prior consent, community attribution, and copyright—and treat model outputs strictly as provisional drafts for community-led review.

---

## 7. Practical Playbook and Open-Source Resources

If you are digitizing a scanned dictionary with MUDIDI, follow this practical workflow distilled from Section 5 of the paper:

1. **Start with Gemini 3 Flash for Stage 1** (`$0.005/page`); switch to Gemini 3.1 Pro (or test Claude Opus 4.7 on Arabic/Latin/Thai) only if a 2–3 page pilot clearly favors it on your script.
2. **A/B test the alphabet list on a small sample.** Keep it only when it improves accuracy on your target script.
3. **Audit 1–2 pages to separate stochastic noise from systematic errors** (glyph confusions like `ʔ` → `?`, mixed-direction flips), add a one-line prompt rule or post-processing fix for persistent patterns, and re-verify on one page before running the whole book.
4. **Review Pass 1 `parse-rules` JSON before full Pass 2.** Fix recurring marker or boundary rules once in JSON, then run Pass 2 with **Gemini 3.1 Pro** (+ SIL MDF manual; test on a sample page whether including the introduction pages helps on predicted Stage 1 text).
5. **Run end-to-end on full volumes**, focusing human effort on Pass 1 rules and final MDF post-editing rather than hand-correcting every intermediate Stage 1 page.

### Resources

The benchmark dataset, evaluation suite, CLI, and a Docker-packaged local web dashboard are all open source:

- **Paper:** [ACL Anthology · 2026.emnlp-main.2501](https://aclanthology.org/2026.emnlp-main.2501/)
- **Code & Web App:** [github.com/naarm-nlp/mudidi](https://github.com/naarm-nlp/mudidi)
- **Dataset:** [Hugging Face · Davidsamuel101/MUDIDI](https://huggingface.co/datasets/Davidsamuel101/MUDIDI)
- **Documentation:** [naarm-nlp.github.io/mudidi](https://naarm-nlp.github.io/mudidi/)
