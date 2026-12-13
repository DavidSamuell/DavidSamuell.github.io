export interface Publication {
  id: string;
  title: string;
  authors: string;
  venue: string;
  year: number;
  award?: string;
  summary: string;
  links: { label: string; href: string }[];
  bibtex: string;
}

export const PUBLICATIONS: Publication[] = [
  {
    id: 'mudidi-emnlp-2026',
    title: 'MUDIDI: A Two-Stage Framework for Multilingual Dictionary Digitization with Language Models',
    authors:
      'David Samuel Setiawan, Temuulen Khishigsuren, Milind Agarwal, Pagnarith Pit, Aso Mahmudi, Ekaterina Vylomova',
    venue: 'EMNLP 2026 (Main Conference)',
    year: 2026,
    award: 'First Author',
    summary:
      'A two-stage pipeline converting scanned multilingual dictionaries into faithful transcriptions and structured SIL Toolbox MDF records. Across a 30-dictionary benchmark, the best LLM setup reached 0.04 character error rate versus 0.26 for the best commercial OCR (Mathpix).',
    links: [
      { label: 'Paper (ACL Anthology)', href: 'https://aclanthology.org/2026.emnlp-main.2501/' },
      { label: 'Code', href: 'https://github.com/naarm-nlp/mudidi' },
      { label: 'Dataset (30 Dictionaries)', href: 'https://huggingface.co/datasets/Davidsamuel101/MUDIDI' },
      { label: 'Docs', href: 'https://naarm-nlp.github.io/mudidi/' },
    ],
    bibtex: `@inproceedings{setiawan-etal-2026-mudidi,
  title     = {MUDIDI: A Two-Stage Framework for Multilingual Dictionary Digitization with Language Models},
  author    = {Setiawan, David Samuel and Khishigsuren, Temuulen and Agarwal, Milind and Pit, Pagnarith and Mahmudi, Aso and Vylomova, Ekaterina},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026},
  pages     = {56806--56842},
  doi       = {10.18653/2026.emnlp-main.2501},
  url       = {https://aclanthology.org/2026.emnlp-main.2501/}
}`,
  },
  {
    id: 'loresmt-eacl-2026',
    title: 'Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via RAG',
    authors: 'David Samuel Setiawan, Raphaël Merx, Jey Han Lau',
    venue: 'LoResMT @ EACL 2026',
    year: 2026,
    award: 'First Author',
    summary:
      'MSc thesis research showing that pairing neural machine translation with retrieval-augmented LLMs and scaling retrieved context volume raised out-of-domain chrF++ from 27.11 to 35.21, nearly matching in-domain translation quality.',
    links: [
      { label: 'Paper (ACL Anthology)', href: 'https://aclanthology.org/2026.loresmt-1.7/' },
    ],
    bibtex: `@inproceedings{setiawan-etal-2026-context,
  title     = {Context Volume Drives Performance: Tackling Domain Shift in Extremely Low-Resource Translation via RAG},
  author    = {Setiawan, David Samuel and Merx, Rapha{\\"e}l and Lau, Jey Han},
  booktitle = {Proceedings for the Ninth Workshop on Technologies for Machine Translation of Low Resource Languages (LoResMT 2026)},
  year      = {2026},
  pages     = {87--101},
  doi       = {10.18653/v1/2026.loresmt-1.7},
  url       = {https://aclanthology.org/2026.loresmt-1.7/}
}`,
  },
  {
    id: 'nusabert-coling-2025',
    title: 'NusaBERT: Teaching IndoBERT to be Multilingual and Multicultural',
    authors: 'Wilson Wongso, David Samuel Setiawan, Steven Limcorn, Ananto Joyoadikusumo',
    venue: 'SEALP @ COLING 2025',
    year: 2025,
    summary:
      'Extended IndoBERT to 13 regional Indonesian languages through targeted vocabulary expansion and continued multilingual pretraining, setting new best results across regional-language benchmarks.',
    links: [
      { label: 'Paper (ACL Anthology)', href: 'https://aclanthology.org/2025.sealp-1.2/' },
      { label: 'Code', href: 'https://github.com/LazarusNLP/NusaBERT' },
      { label: 'Models (HF)', href: 'https://huggingface.co/LazarusNLP/NusaBERT-large' },
    ],
    bibtex: `@inproceedings{wongso-etal-2025-nusabert,
  title     = {NusaBERT: Teaching IndoBERT to be Multilingual and Multicultural},
  author    = {Wongso, Wilson and Setiawan, David Samuel and Limcorn, Steven and Joyoadikusumo, Ananto},
  booktitle = {Proceedings of the Second Workshop in South East Asian Language Processing (SEALP)},
  year      = {2025},
  pages     = {10--26},
  url       = {https://aclanthology.org/2025.sealp-1.2/}
}`,
  },
  {
    id: 'semeval-2025-emotion',
    title: 'Lazarus NLP at SemEval-2025 Task 11: Fine-Tuning Large Language Models for Multi-Label Emotion Classification via Sentence-Label Pairing',
    authors: 'Wilson Wongso, David Setiawan, Ananto Joyoadikusumo, Steven Limcorn',
    venue: 'SemEval-2025',
    year: 2025,
    award: '1st of 38 Teams · Sundanese Track',
    summary:
      'Formulated multi-label emotion detection as sentence-label pairing and fine-tuned Gemma 2 9B with QLoRA, ranking 1st out of 38 teams on the low-resource Sundanese evaluation track.',
    links: [
      { label: 'Paper (ACL Anthology)', href: 'https://aclanthology.org/2025.semeval-1.104/' },
      { label: 'Code', href: 'https://github.com/LazarusNLP/SemEval2025-Emotion-Analysis' },
    ],
    bibtex: `@inproceedings{wongso-etal-2025-lazarus,
  title     = {Lazarus NLP at SemEval-2025 Task 11: Fine-Tuning Large Language Models for Multi-Label Emotion Classification via Sentence-Label Pairing},
  author    = {Wongso, Wilson and Setiawan, David and Joyoadikusumo, Ananto and Limcorn, Steven},
  booktitle = {Proceedings of the 19th International Workshop on Semantic Evaluation (SemEval-2025)},
  year      = {2025},
  pages     = {763--772},
  url       = {https://aclanthology.org/2025.semeval-1.104/}
}`,
  },
  {
    id: 'javanese-lm-icacsis-2021',
    title: 'Causal and Masked Language Modeling of Javanese Language using Transformer-based Architectures',
    authors: 'Wilson Wongso, David Samuel Setiawan, Derwin Suhartono',
    venue: 'ICACSIS 2021',
    year: 2021,
    summary:
      'Trained and benchmarked causal and masked Transformer language models for Javanese, establishing early open pretrained checkpoints for one of Southeast Asia’s largest under-resourced languages.',
    links: [
      { label: 'Paper (IEEE Xplore)', href: 'https://ieeexplore.ieee.org/document/9631331' },
    ],
    bibtex: `@inproceedings{wongso2021javanese,
  title     = {Causal and Masked Language Modeling of Javanese Language using Transformer-based Architectures},
  author    = {Wongso, Wilson and Setiawan, David Samuel and Suhartono, Derwin},
  booktitle = {2021 International Conference on Advanced Computer Science and Information Systems (ICACSIS)},
  pages     = {1--7},
  year      = {2021},
  doi       = {10.1109/ICACSIS53237.2021.9631331}
}`,
  },
];
