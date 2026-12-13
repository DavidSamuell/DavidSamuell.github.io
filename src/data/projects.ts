export interface Project {
  name: string;
  tagline: string;
  description: string;
  tags: string[];
  links: { label: string; href: string }[];
}

export const PROJECTS: Project[] = [
  {
    name: 'llm-second-brain',
    tagline: 'Self-Hostable Shared Memory for AI Coding Agents',
    description:
      'Shared team memory for Claude Code and Codex built for Bookbot’s engineering team: MCP gateway with OAuth 2.1, audit logging, version history, secret scanning, session hooks for logging decisions and evals, and nightly agent linting.',
    tags: ['Agentic AI', 'MCP', 'OAuth 2.1', 'Claude Code'],
    links: [
      { label: 'GitHub', href: 'https://github.com/DavidSamuell/llm-second-brain' },
    ],
  },
  {
    name: 'MUDIDI',
    tagline: 'LLM Pipeline for Multilingual Dictionary Digitization',
    description:
      'Python package (CLI, YAML configs, web dashboard) implementing a two-stage VLM/LLM framework that converts scanned archival dictionaries into SIL Toolbox MDF records, paired with a 30-dictionary benchmark on Hugging Face.',
    tags: ['Document AI', 'Low-Resource NLP', 'EMNLP 2026'],
    links: [
      { label: 'GitHub', href: 'https://github.com/naarm-nlp/mudidi' },
      { label: 'Dataset', href: 'https://huggingface.co/datasets/Davidsamuel101/MUDIDI' },
      { label: 'Docs', href: 'https://naarm-nlp.github.io/mudidi/' },
    ],
  },
  {
    name: 'Bookbot Speech Models & Datasets',
    tagline: 'On-Device Phoneme Recognition, ASR & TTS',
    description:
      'Open-sourced streaming Spanish phoneme recognition model and IPA training datasets on Hugging Face, built alongside Bookbot’s production on-device ASR/TTS systems across English, Indonesian, Spanish, and Swahili.',
    tags: ['Voice AI', 'On-Device ASR', 'TTS', 'ONNX'],
    links: [
      { label: 'Hugging Face Org', href: 'https://huggingface.co/bookbot' },
    ],
  },
  {
    name: 'NusaBERT & LazarusNLP',
    tagline: 'Multilingual & Multicultural Indonesian Encoders',
    description:
      'Extended IndoBERT to 13 regional Indonesian languages (SEALP @ COLING 2025) and built open models and datasets for Indonesian and regional NLP, including our 1st-place SemEval-2025 Sundanese emotion system.',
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
      'Portable, manifest-driven skill groups (Slurm HPC, deep research, UI taste extraction, engineering workflows) managed by a deterministic stdlib Python installer with conflict preflights and rollback.',
    tags: ['Developer Tooling', 'AI Agents', 'Python'],
    links: [
      { label: 'GitHub', href: 'https://github.com/DavidSamuell/agent-toolkit' },
    ],
  },
  {
    name: 'ECC-Guide',
    tagline: 'Practical Guide to Everything Claude Code',
    description:
      'Concise field guide covering practical skills, hooks, and workflow patterns for day-to-day software engineering with coding agents.',
    tags: ['Documentation', 'Coding Agents'],
    links: [
      { label: 'GitHub', href: 'https://github.com/DavidSamuell/ECC-Guide' },
    ],
  },
];
