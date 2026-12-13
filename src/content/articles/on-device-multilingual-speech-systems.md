---
title: "Notes on Shipping On-Device Multilingual Speech Systems"
date: 2026-03-08
description: "Architecture and MLOps lessons from building production on-device ASR and TTS across English, Indonesian, Swahili, and Colombian Spanish."
tags: ["Speech", "ASR", "TTS", "MLOps"]
heroImage: "/images/articles/on-device-speech.svg"
heroAlt: "Speech waveform flowing into on-device streaming ASR and TTS blocks"
---

Running speech recognition (ASR) and text-to-speech (TTS) directly on consumer mobile devices introduces constraints that rarely show up in cloud benchmarks: tight memory budgets, cold-start latency, intermittent connectivity, and diverse child speech acoustics.

At [Bookbot](https://huggingface.co/bookbot), I work on on-device ASR and TTS across **English, Indonesian, Swahili, and Colombian Spanish**, alongside the LLM/RAG services, release-gating evaluation harnesses, and MLOps pipelines that support them. Using a multi-stage LLM-as-judge labelling pipeline over 1,400+ hours of noisy production audio to build a 400+ hour labelled dataset, our phoneme recognition model cut error rate from **21.7% to 11.3%** (48% relative) on Bookbot’s human-annotated children’s reading test set.

## What matters most on-device

When a model needs to run interactively in a literacy app, raw benchmark WER is only part of the picture:

- **Latency predictability**: Tail latency on mid-range mobile CPUs matters more than peak GPU throughput. Quantization-aware export and careful audio chunking keep feedback responsive.
- **Accent and age distribution**: Child speech differs substantially from adult read speech in pitch, pacing, disfluency, and pronunciation. Curating clean, representative training and evaluation splits across every target dialect pays larger dividends than swapping architectures.
- **Reproducible MLOps**: Automating dataset versioning, acoustic validation, quantization checks, and regression gates prevents subtle accuracy drops before a model bundle ever reaches devices.

## Closing the loop

Combining domain-specific speech evaluation with disciplined release tooling makes it feasible for a small engineering team to maintain multiple languages simultaneously while shipping steady improvements to learners.
