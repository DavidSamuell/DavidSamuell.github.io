---
title: "Why Adult WER Benchmarks Miss Child Literacy ASR Failures"
date: 2026-08-19
description: "Standard word error rate treats harmless filler pauses and phonetically critical mispronunciations identically. Evaluation needs to match the reading task."
tags: ["Speech", "ASR", "Evaluation"]
---

When building on-device ASR for early readers, optimizing purely for aggregate WER on general speech datasets can steer models in the wrong direction. Strong language-model priors often "autocorrect" a child's misread word into the expected sentence—lowering WER on paper while hiding the exact reading hesitation the app needs to detect.

Evaluating phoneme-level sensitivity, latency per utterance, and age-stratified error slices alongside WER gives a far more honest signal of real-world quality.
