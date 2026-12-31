---
title: LIC Policy AI Assistant
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.42.0
app_file: app.py
pinned: false
---

# LIC Policy AI Assistant (100% Free Stack)

An independent, informational AI chatbot for Life Insurance Corporation of India (LIC) policy questions built on a **₹0-cost, open-source stack** and hosted on **Hugging Face Spaces (Free Tier)**.

> **Disclaimer:** This is an **independent informational AI tool**, not an official Life Insurance Corporation of India (LIC) website or service. Always confirm premium rates, bonus rates, eligibility, and policy terms with an official LIC branch, licensed agent, or [licindia.in](https://licindia.in).

## Features
- **Tab 1 — User Chat Interface:** ChatGPT-style Q&A strictly grounded in uploaded LIC PDF documents, with clickable source document citations (filename, page number, detected UIN).
- **Tab 2 — Password-Protected Admin Dashboard:** Upload multiple LIC brochures/policy wordings (`.pdf`), inspect indexed files, delete outdated documents, and rebuild the local FAISS knowledge base in one click.
- **Strict AI Guardrails:** Answers only from uploaded PDFs, cites plan name and UIN when available, refuses to guess missing information, and never asks for sensitive personal data (Aadhaar, PAN, policy numbers, or phone numbers).

## Tech Stack (₹0 Cost)
- **UI & Admin Panel:** Streamlit
- **LLM:** `openai/gpt-oss-120b` via Groq Free API (`langchain-groq`, overridable with `GROQ_MODEL`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local CPU)
- **Vector Store:** Local FAISS index (`faiss-cpu`)
- **PDF Parsing & Chunking:** `pypdf` + `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 200)

## Required Secrets
Add these under **Space Settings → Variables and secrets**:
- `GROQ_API_KEY` — Free API key from [console.groq.com](https://console.groq.com)
- `ADMIN_PASSWORD` — Strong password of your choice for the Admin Dashboard tab

## Local Run
```bash
pip install -r requirements.txt
cp .env.example .env  # fill in GROQ_API_KEY and ADMIN_PASSWORD
streamlit run app.py
