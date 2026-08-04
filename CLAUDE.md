# Project: Agentic AML Alert Triage

## What this is
A 6-layer alert disposition pipeline over the IBM AML benchmark dataset.
Deterministic rules generate alerts; an agent loop gathers context; a single
LLM call drafts a disposition; routing and human approval follow.

## Rules for you (Claude)
- Build ONE file at a time. Never scaffold multiple modules in one go.
- No LangChain, no CrewAI, no agent frameworks. The agent loop is written by hand.
- Every LLM call goes through src/llm.py. Never call a provider SDK directly elsewhere.
- All thresholds and magic numbers live in src/config.py. Never hardcode them.
- Prefer clear code over clever code. I have to explain every line in an interview.
- After writing a file, tell me in 3 sentences what it does and how to test it.
- If a spec is ambiguous, ASK me. Do not guess and move on.

## Stack
Python 3.11, pandas, pydantic v2, openai SDK (Groq via base_url), streamlit
