export interface SkillGroup {
  category: string;
  summary: string;
  items: string[];
}

export const SKILL_GROUPS: SkillGroup[] = [
  {
    category: 'Generative AI & Agents',
    summary: 'Claude, OpenAI GPT, Gemini (Vertex AI), tool-calling agents, MCP servers, Claude Code / Codex',
    items: [
      'Claude',
      'OpenAI GPT',
      'Gemini (Vertex AI)',
      'Tool-Calling Agents',
      'Multi-Step LLM Workflows',
      'MCP Servers',
      'Structured Outputs',
      'Headless Coding Agents (Claude Code, Codex)',
      'Prompt & Context Engineering',
    ],
  },
  {
    category: 'RAG & Data',
    summary: 'Embeddings, semantic search, Pinecone, Redis semantic caching, Azure Cosmos DB, SQL',
    items: [
      'Retrieval-Augmented Generation',
      'Embeddings & Semantic Search',
      'Pinecone',
      'Redis Semantic Caching',
      'Azure Cosmos DB',
      'SQL',
    ],
  },
  {
    category: 'Guardrails & Evaluation',
    summary: 'LLM-as-judge, human-in-the-loop approval gates, release-gating ASR/TTS & regression harnesses',
    items: [
      'LLM-as-Judge',
      'Human-in-the-Loop Approval Gates',
      'Audited Writes',
      'Release-Gating Evaluation Harnesses',
      'Production Regression Replays',
      'Ablations & Human Annotation',
    ],
  },
  {
    category: 'ML & Speech',
    summary: 'PyTorch, Hugging Face, LoRA/QLoRA, on-device ASR/TTS, phoneme recognition, ONNX, TensorRT',
    items: [
      'PyTorch',
      'Hugging Face Transformers',
      'LoRA / QLoRA Fine-Tuning',
      'ASR & Phoneme Recognition',
      'TTS',
      'Multi-GPU DDP',
      'ONNX & TensorRT',
      'On-Device Optimization',
      'MLflow & Weights & Biases',
    ],
  },
  {
    category: 'Backend & Cloud',
    summary: 'Async Python (asyncio, gRPC streaming), FastAPI, Flask, Docker, GCP, Azure, AWS, OAuth 2.1, CI/CD',
    items: [
      'Python',
      'Async Python (asyncio, gRPC streaming)',
      'FastAPI',
      'REST APIs (Flask)',
      'pytest',
      'Docker',
      'GCP (Cloud Run, Cloud Functions)',
      'Azure (Blob Storage, Functions)',
      'AWS (EC2, S3)',
      'OAuth 2.1 & Audit Logging',
      'CI/CD',
    ],
  },
];
