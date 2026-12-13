---
title: "NusaBERT: Extending Indonesian Encoders to Regional Languages"
date: 2025-11-20
description: "How we built multilingual and multicultural Indonesian encoders with LazarusNLP for COLING 2025."
tags: ["Indonesian NLP", "Pretraining", "LazarusNLP", "COLING 2025"]
heroImage: "/images/articles/nusabert-vocab.svg"
heroAlt: "NusaBERT encoder architecture serving Indonesian, Javanese, Sundanese, and regional languages"
---

Indonesia is home to over 700 living languages, yet most Indonesian NLP models are trained almost exclusively on standard Bahasa Indonesia. When applied to regional languages such as Javanese, Sundanese, Minangkabau, or Batak—or code-switched local text—standard tokenizers fragment words aggressively and representations degrade.

With the [LazarusNLP](https://huggingface.co/LazarusNLP) team, we introduced **[NusaBERT](https://github.com/LazarusNLP/NusaBERT)** (SEALP @ COLING 2025), extending IndoBERT to **13 regional Indonesian languages** and setting new best results across regional-language benchmarks without throwing away strong Indonesian language understanding.

## Vocabulary expansion and continued pretraining

Rather than training a massive multilingual encoder from scratch, NusaBERT builds on an existing Indonesian backbone and adapts it systematically:

- **Targeted vocabulary extension**: Adds subword tokens covering regional Indonesian languages so common stems and affixes are represented cleanly rather than split into character fragments.
- **Multilingual continued pretraining**: Adapts both the newly initialized embeddings and transformer layers across curated Indonesian and regional corpora.
- **Multicultural evaluation**: Benchmarks models not just on standard Indonesian tasks, but across regional classification, NLI, and culturally grounded datasets.

## Open checkpoints

All models and training scripts are released openly through LazarusNLP:

- **Paper:** [ACL Anthology · 2025.sealp-1.2](https://aclanthology.org/2025.sealp-1.2/)
- **Code:** [github.com/LazarusNLP/NusaBERT](https://github.com/LazarusNLP/NusaBERT)
- **Checkpoints:** [huggingface.co/LazarusNLP/NusaBERT-large](https://huggingface.co/LazarusNLP/NusaBERT-large)
