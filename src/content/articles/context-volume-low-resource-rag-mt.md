---
title: "Context Volume Drives Performance in Extremely Low-Resource RAG Translation"
date: 2026-06-18
description: "Key takeaways from our LoResMT @ EACL 2026 paper on tackling domain shift in extremely low-resource machine translation using retrieval-augmented generation."
tags: ["RAG", "Machine Translation", "Low-Resource NLP", "EACL 2026"]
heroImage: "/images/articles/rag-context-mt.svg"
heroAlt: "Scaling curve illustrating retrieved context volume improving low-resource translation under domain shift"
---

In extremely low-resource machine translation, the training or reference corpus you have on hand rarely matches the domain you need to translate at test time. Fine-tuning alone can overfit to a narrow genre, while zero-shot prompting struggles with unseen vocabulary and syntax.

In our LoResMT @ EACL 2026 paper, **[Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via RAG](https://aclanthology.org/2026.loresmt-1.7/)** (originally my MSc thesis at The University of Melbourne), we examine how retrieval-augmented generation behaves when target-domain parallel data is scarce or absent. Pairing NMT with RAG-grounded LLMs raised out-of-domain **chrF++ from 27.11 to 35.21**, nearly matching in-domain translation quality.

## Retrieval breadth under domain shift

Most RAG setups default to pulling a handful of top-`k` nearest neighbors (`k = 3` or `5`). Under severe domain shift, however, the closest sentence-level matches often share only a fraction of the terminology or grammatical constructions required for a target sentence.

Scaling retrieved context volume gives the model broader lexical and structural evidence in-context:

- **Terminology coverage**: Rare content words that never appear in the top 5 neighbors frequently surface when retrieving a larger pool of parallel examples or dictionary glosses.
- **Morphosyntactic grounding**: Seeing multiple surface realizations of a low-resource language stabilizes word order and affixation even when the topic shifts.

## Practical design considerations

When deploying RAG for low-resource translation, three details matter as much as the base model:

1. **Deduplication and diversity**: Packing near-duplicate segments wastes context budget without adding lexical coverage.
2. **Lexical + dense hybrid retrieval**: Pure dense embeddings often degrade on unseen low-resource languages; combining character n-gram or BM25 matching with dense retrieval keeps recall intact.
3. **Clear delimiter formatting**: Consistent source/target pair formatting helps the model copy exact orthography from retrieved examples rather than drifting toward a higher-resource related language.
