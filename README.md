# FastAPI RAG Hallucination Demo — See Why RAG Fails (and How to Fix It)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/fastapi-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/chromadb-latest-orange.svg)](https://www.trychroma.com/)
[![VectorLens](https://img.shields.io/badge/VectorLens-integrated-purple.svg)](https://github.com/vectorlens/vectorlens)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

## Problem Statement

Retrieval-Augmented Generation (RAG) systems are powerful but fragile. Even when documents are in your vector database, your LLM can:
- **Ignore retrieved context** and generate false information
- **Hallucinate facts** outside the knowledge base
- **Pick the wrong chunks** due to poor retrieval
- **Contradict itself** when context is incomplete
- **Confabulate citations** that don't exist in source docs

This demo shows **5 real failure modes** that plague RAG systems in production—and how **VectorLens** catches them in real time.

---

## 5 RAG Hallucination Failure Modes

| Mode | What Happens | Example |
|------|--------------|---------|
| **No Grounding** | LLM ignores retrieval context entirely | "Python was invented in 1984" (not in docs) |
| **Retriever Miss** | Wrong k-nearest neighbors selected | Query about Python 2 returns Python 3.11 features |
| **Semantic Mismatch** | Retrieved chunks don't actually answer query | "What is Python?" returns framework docs |
| **Incomplete Context** | Too few documents to answer fully | "Compare Python and Go" but only Python docs exist |
| **Contradicting Sources** | Multiple chunks contradict each other | "Python 2 is maintained" vs "Python 2 reached EOL in 2020" |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/vectorlens/fastapi-rag-hallucination-demo
cd fastapi-rag-hallucination-demo
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
```

### 2. Set OpenAI API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
export OPENAI_API_KEY=sk-your-key-here
```

### 3. Run the Demo

```bash
python main.py
```

You'll see:
- **FastAPI server** at `http://127.0.0.1:8000`
- **VectorLens dashboard** at `http://127.0.0.1:7756`

### 4. Test Hallucinations

Open another terminal:

```bash
# This will hallucinate (LLM ignores context)
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "When was Python first released?"}'

# Watch the dashboard at http://127.0.0.1:7756 to see VectorLens catching it
```

---

## VectorLens Integration: Catching Hallucinations in Real Time

VectorLens hooks into your RAG pipeline and **visually monitors** every retrieval and generation step.

### What You'll See on the Dashboard

When you query the API:

1. **Retrieval Step** — Shows which documents were fetched and their relevance scores
2. **Context Window** — Displays the exact text passed to the LLM
3. **Generated Response** — Shows what the LLM produced
4. **Grounding Check** — RED flag if response contains facts not in retrieved context
5. **Confidence Score** — How confident VectorLens is that the answer is grounded

### Example: "When was Python first released?"

**Without VectorLens:**
- You get: "Python was first released on February 20, 1991, created by Guido van Rossum..."
- You think: "Great, the RAG system works!"
- Reality: The answer is correct, but the LLM might have used training data, not the documents

**With VectorLens:**
- Dashboard shows: ✓ Retrieved 5 documents about Python
- Context window shows: "Python is a high-level programming language..."
- Grounding analysis shows: ⚠️ "February 20, 1991" is NOT in any retrieved document
- Confidence: 0.42 (LOW) — Red flag in dashboard

Now you know: **The LLM hallucinated the date.** Fix it by adding a system prompt.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Your Application                      │
│                    (FastAPI /query)                      │
└────────────────┬────────────────────────────────────────┘
                 │
                 ↓
        ┌─────────────────┐
        │  VectorLens     │
        │  Integration    │ ← Intercepts all LLM calls
        │  (observe())    │
        └────────┬────────┘
                 │
        ┌────────↓─────────────┐
        │                      │
        ↓                      ↓
   ┌──────────┐         ┌──────────────┐
   │ ChromaDB │         │   OpenAI     │
   │ (Embed & │         │   (Generate) │
   │  Retrieve)│        └──────────────┘
   └──────────┘
        │
        └──→ VectorLens Dashboard (http://127.0.0.1:7756)
             - Live trace visualization
             - Grounding analysis
             - Confidence scores
```

---

## Code Structure

```
fastapi-rag-hallucination-demo/
├── main.py                 # FastAPI app + VectorLens integration
├── broken_rag.py          # 3 failure modes (intentionally broken)
├── fixed_rag.py           # Corrected RAG with system prompt
├── requirements.txt       # Dependencies
├── .env.example           # API key template
└── README.md              # This file
```

---

## Run the Broken vs. Fixed Pipeline

### See the Problem:

```bash
python -c "from broken_rag import demonstrate_hallucinations; demonstrate_hallucinations()"
```

Output shows:
- Mode 1: "No Grounding" — LLM invents facts
- Mode 2: "Retriever Miss" — k=1 grabs wrong chunk
- Mode 3: "Incomplete Context" — topic not in docs

### See the Fix:

```bash
python -c "from fixed_rag import demonstrate_fix; demonstrate_fix()"
```

Output shows:
- Proper system prompt enforcing grounding
- k=5 retrieval for better coverage
- Clear failure modes documented

---

## Integration with Your Own RAG

To add VectorLens to your RAG:

```python
import vectorlens
from langchain.chat_models import ChatOpenAI

# Start the dashboard (runs on http://127.0.0.1:7756)
vectorlens.serve()

# Wrap your LLM
llm = ChatOpenAI(model="gpt-3.5-turbo")
llm = vectorlens.observe(llm)  # Now all calls are traced

# Use RAG as normal
response = llm.predict(...)  # VectorLens records this
```

---

## Next Steps

1. **Explore Failure Modes** — Run `broken_rag.py`, watch the dashboard
2. **Add Your Docs** — Replace sample documents with your own knowledge base
3. **Fine-Tune Prompts** — Use VectorLens grounding scores to improve system prompts
4. **Monitor Production** — VectorLens works in deployed FastAPI apps too

---

## FAQ

**Q: Why does my RAG hallucinate even with documents in the vector store?**
A: The LLM doesn't know to *restrict* itself to the retrieved context. It uses all its training data unless you force it with a system prompt (see `fixed_rag.py`).

**Q: Can VectorLens catch hallucinations in production?**
A: Yes. VectorLens integrates with any LangChain LLM wrapper. Deploy the dashboard separately to monitor live RAG calls.

**Q: What if I don't have an OpenAI API key?**
A: You can use any LangChain-compatible LLM (Anthropic, Hugging Face, local Ollama, etc.). VectorLens works with all of them.

**Q: Does VectorLens slow down inference?**
A: Minimal overhead. Dashboard runs async; tracing adds ~5-10ms per call.

---

## License

MIT

---

## See Also

- [VectorLens GitHub](https://github.com/vectorlens/vectorlens)
- [LangChain Docs](https://python.langchain.com/)
- [ChromaDB](https://www.trychroma.com/)
- [RAG Hallucination Literature](https://arxiv.org/search/?query=rag+hallucination&searchtype=all)

---

**Made for developers who want to ship RAG systems that actually work.**
