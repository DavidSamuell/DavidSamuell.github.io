---
title: "Shared Memory and Portable Skills for AI Coding Agents"
date: 2026-11-28
description: "Why I built llm-second-brain (MCP shared team memory with OAuth 2.1 and nightly linting) alongside agent-toolkit for portable skills across Claude Code and Codex."
tags: ["Agentic AI", "MCP", "Developer Tooling"]
---

Running AI coding agents across a team—and across a laptop and an HPC cluster—quickly exposes two failure modes: agents forget past engineering decisions between sessions, and local skill folders drift out of sync.

To solve the memory side for Bookbot’s engineering team, I built [llm-second-brain](https://github.com/DavidSamuell/llm-second-brain): a self-hostable MCP gateway with OAuth 2.1, audit logging, secret scanning, session hooks that capture decisions and eval results, and nightly agent jobs that lint the knowledge base. For portable skill instructions, [agent-toolkit](https://github.com/DavidSamuell/agent-toolkit) manages versioned skill groups behind a zero-dependency Python installer (`manage.py`) with hash verification and rollback.
