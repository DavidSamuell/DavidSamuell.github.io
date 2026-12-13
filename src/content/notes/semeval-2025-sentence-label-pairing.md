---
title: "Sentence-Label Pairing for Low-Resource Multi-Label Emotion Detection"
date: 2025-09-12
description: "Reframing multi-label classification as explicit sentence-label pairs with QLoRA fine-tuning on Gemma 2 9B ranked 1st of 38 teams on the Sundanese track at SemEval-2025."
tags: ["SemEval-2025", "Fine-Tuning", "Low-Resource NLP"]
---

In our SemEval-2025 Task 11 submission with [LazarusNLP](https://github.com/LazarusNLP/SemEval2025-Emotion-Analysis), turning multi-label emotion classification into sentence-label pairing and fine-tuning **Gemma 2 9B with QLoRA** gave the model a much cleaner binary decision boundary per emotion.

Instead of forcing a single forward pass to balance rare co-occurring labels under limited low-resource training data, pairing each text with candidate emotion descriptions let the model leverage cross-lingual semantics—ranking **1st out of 38 teams** on the Sundanese track.
