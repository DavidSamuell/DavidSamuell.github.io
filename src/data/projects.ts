export interface Project {
  name: string;
  tagline: string;
  description: string;
  tags: string[];
  links: { label: string; href: string }[];
}

export const PROJECTS: Project[] = [
  {
    name: 'MUDIDI',
    tagline: 'Multilingual Dictionary Digitization Pipeline',
    description:
      'Two-stage VLM and LLM pipeline that converts scanned archival multilingual dictionaries into clean transcriptions and SIL Toolbox MDF entries, complete with benchmark splits and documentation.',
    tags: ['Document AI', 'Low-Resource NLP', 'EMNLP 2026'],
    links: [
      { label: 'GitHub', href: 'https://github.com/naarm-nlp/mudidi' },
      { label: 'Dataset', href: 'https://huggingface.co/datasets/Davidsamuel101/MUDIDI' },
      { label: 'Docs', href: 'https://naarm-nlp.github.io/mudidi/' },
    ],
  },
  {
    name: 'Bookbot Speech & Language Systems',
    tagline: 'On-Device Multilingual ASR, TTS & RAG',
    description:
      'Production on-device speech recognition and text-to-speech models supporting child literacy across English, Indonesian, Swahili, and Colombian Spanish, paired with LLM/RAG services and end-to-end MLOps.',
    tags: ['On-Device ASR', 'TTS', 'MLOps', 'RAG'],
    links: [
      { label: 'Hugging Face Org', href: 'https://huggingface.co/bookbot' },
    ],
  },
  {
    name: 'NusaBERT & LazarusNLP',
    tagline: 'Open Indonesian & Regional Language Models',
    description:
      'Collaborative open-research effort building multicultural pretrained encoders, benchmarks, and fine-tuned models for Indonesian and regional languages including Javanese and Sundanese.',
    tags: ['Pretraining', 'Indonesian NLP', 'COLING 2025'],
    links: [
      { label: 'NusaBERT Code', href: 'https://github.com/LazarusNLP/NusaBERT' },
      { label: 'Models', href: 'https://huggingface.co/LazarusNLP' },
    ],
  },
  {
    name: 'agent-toolkit',
    tagline: 'Grouped Coding-Agent Skills & Installer',
    description:
      'Portable, versioned skill groups and a deterministic stdlib Python installer for managing research, HPC (Slurm), UI design extraction, and software engineering workflows across coding agents.',
    tags: ['Developer Tooling', 'AI Agents', 'Python'],
    links: [
      { label: 'GitHub', href: 'https://github.com/DavidSamuell/agent-toolkit' },
    ],
  },
  {
    name: 'ECC-Guide',
    tagline: 'Practical Guide to Everything Claude Code',
    description:
      'A concise, example-driven guide distilling practical patterns, hooks, skills, and workflow ergonomics for productive day-to-day software engineering with coding agents.',
    tags: ['Documentation', 'Coding Agents'],
    links: [
      { label: 'GitHub', href: 'https://github.com/DavidSamuell/ECC-Guide' },
    ],
  },
];
