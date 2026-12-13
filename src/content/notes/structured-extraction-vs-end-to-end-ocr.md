---
title: "Separating Visual Transcription from Schema Formatting in VLMs"
date: 2026-11-04
description: "Asking a vision-language model to transcribe archival text and emit strict structured markup in one shot compounds errors. Splitting the pipeline makes both stages easier to verify."
tags: ["Document AI", "VLMs", "MUDIDI"]
---

While developing [MUDIDI](https://github.com/naarm-nlp/mudidi), one pattern showed up consistently across scanned dictionaries: whenever a vision-language model had to track complex multi-column layout *and* remember strict SIL Toolbox MDF field rules at the same time, it dropped subtle diacritics or merged adjacent senses.

Splitting the workflow into a transcription pass followed by a dedicated text-to-MDF structuring pass immediately made errors legible. You can audit OCR fidelity against the scan first, then validate MDF field completeness deterministically without re-running image inference.
