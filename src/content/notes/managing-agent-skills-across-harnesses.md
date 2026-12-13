---
title: "Keeping Coding-Agent Skills Portable Across Harnesses"
date: 2026-11-28
description: "Why I built agent-toolkit: grouping reusable skills for research, HPC Slurm jobs, and UI engineering behind a deterministic stdlib Python installer."
tags: ["Developer Tooling", "AI Agents"]
---

Switching between coding-agent harnesses on a workstation and an HPC cluster quickly leads to drifting prompts and copy-pasted skill folders.

In [agent-toolkit](https://github.com/DavidSamuell/agent-toolkit), I grouped my personal skills—covering Slurm CPU/GPU jobs, deep research, UI taste extraction, and software engineering workflows—under explicit manifests with a zero-dependency Python installer (`manage.py`) that hashes installed trees, preflights conflicts, and rolls back cleanly on failure.
