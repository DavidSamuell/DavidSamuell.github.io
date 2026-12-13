---
title: "MUDIDI: Digitizing Multilingual Dictionaries with Two-Stage Language Models"
date: 2026-10-15
description: "Why separating layout-aware transcription from SIL Toolbox MDF structuring makes archival dictionary digitization far more reliable for low-resource languages."
tags: ["Low-Resource NLP", "Document AI", "EMNLP 2026"]
heroImage: "/images/articles/mudidi-pipeline.svg"
heroAlt: "MUDIDI two-stage framework diagram: scanned dictionary pages to Stage 1 transcription to Stage 2 SIL Toolbox MDF structuring"
featured: true
---

Many of the richest lexical resources for low-resource and endangered languages still exist only as scanned, multi-column print dictionaries. Turning those scans into machine-readable lexicons is a bottleneck for downstream machine translation, morphological analysis, and community language tools.

In our EMNLP 2026 (main conference) paper, **[MUDIDI: A Two-Stage Framework for Multilingual Dictionary Digitization with Language Models](https://aclanthology.org/2026.emnlp-main.2501/)**, we explore how to convert scanned dictionary pages into faithful transcriptions and structured **SIL Toolbox MDF** (Multi-Dictionary Formatter) records. Across a 30-dictionary benchmark, our best LLM setup reached **0.04 character error rate (CER)** compared to **0.26** for the best commercial OCR baseline (Mathpix).

## Why single-pass OCR + parsing breaks down

Asking a vision-language model to read a dense archival page *and* emit valid SIL Toolbox MDF in a single pass mixes two very different failure modes:

- **Visual transcription errors**: dropped diacritics, merged columns, skipped sub-entries, or hallucinated orthography on unfamiliar scripts.
- **Structural formatting drift**: malformed `\lx`, `\ps`, `\ge`, or `\xv` markers when an entry has irregular senses, nested sub-lemmas, or cross-references.

When both happen together, debugging is difficult and errors in layout reading silently corrupt the downstream lexical schema.

## Decoupling Stage 1 and Stage 2

MUDIDI splits the task into two explicit stages:

1. **Stage 1 — Faithful Page Transcription**: Focuses exclusively on reading column order, typography, headwords, part-of-speech cues, glosses, and diacritics directly from the scan without forcing rigid schema syntax.
2. **Stage 2 — Structured MDF Parsing**: Consumes the verified transcription and maps entries into canonical SIL Toolbox MDF markers (`\lx`, `\ps`, `\ge`, `\xv`, `\xe`), where text-only language models excel at schema consistency.

```text
\lx basa
\ps n.
\ge language
\xv Basa punika wigati sanget.
\xe Language is very important.
```

Separating the visual reading objective from the structural parsing objective lets each stage be evaluated, prompted, and iterated independently—and allows linguists to spot-check transcriptions before committing entries to a lexical database.

## Open resources

Everything from the paper is publicly available so researchers and documentation teams can adapt the pipeline to their own archives:

- **Paper:** [ACL Anthology · 2026.emnlp-main.2501](https://aclanthology.org/2026.emnlp-main.2501/)
- **Code:** [github.com/naarm-nlp/mudidi](https://github.com/naarm-nlp/mudidi)
- **Dataset:** [Hugging Face · Davidsamuel101/MUDIDI](https://huggingface.co/datasets/Davidsamuel101/MUDIDI)
- **Documentation:** [naarm-nlp.github.io/mudidi](https://naarm-nlp.github.io/mudidi/)
