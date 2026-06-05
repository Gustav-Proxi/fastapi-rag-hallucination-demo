<h1 align="center">FastAPI RAG Hallucination Demo</h1>

<p align="center"><em>See exactly why RAG hallucinates — 5 real failure modes, debugged live with VectorLens.</em></p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-58A6FF?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.104-58A6FF?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB-0.4-7C3AED?style=flat-square" alt="ChromaDB"></a>
  <a href="https://github.com/Gustav-Proxi/vectorlens"><img src="https://img.shields.io/badge/VectorLens-companion-7C3AED?style=flat-square" alt="VectorLens"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#failure-modes">Failure Modes</a> · <a href="#quick-start">Quick Start</a> · <a href="#architecture">Architecture</a> · <a href="#project-structure">Project Structure</a>
</p>

---

## Overview

RAG systems are powerful but fail in non-obvious ways. Even when the right documents are in your vector store, your LLM can:

- **Ignore retrieved context** and answer from training data
- **Hallucinate facts** that appear nowhere in your knowledge base
- **Miss the right chunks** because of poor retrieval (`k` too small)
- **Confabulate citations** to documents that don't exist
- **Contradict itself** when retrieved chunks conflict

This demo wires together FastAPI + ChromaDB + LangChain into a minimal RAG pipeline, then deliberately breaks it in five ways. [VectorLens](https://github.com/Gustav-Proxi/vectorlens) hooks into every LLM call and shows — on a live local dashboard — exactly which failure mode triggered and why.

---

## Failure Modes

| # | Mode | What Happens | VectorLens Signal |
|---|------|--------------|-------------------|
| 1 | **No Grounding** | LLM ignores retrieved context, answers from training data | Response facts absent from context window |
| 2 | **Retriever Miss** | `k=1` grabs the wrong nearest neighbor | Retrieved chunk score is weak; answer ungrounded |
| 3 | **Semantic Mismatch** | Retrieved chunks are topically adjacent but don't answer the query | High cosine similarity, low answer coverage |
| 4 | **Incomplete Context** | Topic is simply not in the knowledge base | All relevance scores > 0.5; LLM fabricates anyway |
| 5 | **Contradicting Sources** | Two retrieved chunks make opposing claims | Response stitches contradictions without flagging them |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Gustav-Proxi/fastapi-rag-hallucination-demo
cd fastapi-rag-hallucination-demo
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Or use the automated setup script:

```bash
./quickstart.sh
```

### 2. Set your OpenAI key

```bash
cp .env.example .env
# edit .env — add OPENAI_API_KEY=sk-...
```

### 3. Run

```bash
python main.py
```

- FastAPI server: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- VectorLens dashboard: `http://127.0.0.1:7756`

### 4. Trigger a hallucination

```bash
# Broken endpoint — no grounding constraint
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "When was Python first released?"}'

# Fixed endpoint — strict grounding
curl -X POST http://127.0.0.1:8000/query-fixed \
  -H "Content-Type: application/json" \
  -d '{"query": "When was Python first released?"}'
```

Watch the VectorLens dashboard at `http://127.0.0.1:7756` as each call comes in — the broken endpoint will show a low confidence score and a red grounding flag.

### 5. Run broken vs. fixed pipelines directly

```bash
# See 3 failure modes in your terminal
python -c "from broken_rag import demonstrate_hallucinations; demonstrate_hallucinations()"

# See the corrected versions
python -c "from fixed_rag import demonstrate_fix; demonstrate_fix()"
```

---

## Architecture

```mermaid
flowchart TD
    Client(["HTTP Client"]) -->|POST /query or /query-fixed| API["FastAPI\n(main.py)"]
    API --> Retriever["ChromaDB\nk-NN retrieval"]
    Retriever -->|top-k chunks| Prompt["Prompt Assembly\n(broken or grounded)"]
    Prompt -->|context + question| LLM["OpenAI\ngpt-3.5-turbo"]
    LLM -->|response| VL["VectorLens\nobserve()"]
    VL -->|traced call| Dashboard["Dashboard\n127.0.0.1:7756"]
    VL -->|QueryResponse| API
```

The key difference between `/query` (broken) and `/query-fixed` is the system prompt. The broken prompt does not instruct the LLM to restrict itself to the retrieved context — so it freely uses training-data knowledge. The fixed prompt adds an explicit grounding constraint and a fallback instruction (`"I don't have this information"`).

---

## VectorLens Integration

VectorLens is the companion observability tool ([Gustav-Proxi/vectorlens](https://github.com/Gustav-Proxi/vectorlens)). It requires zero configuration: call `vectorlens.serve()` once to start the dashboard, then wrap your LLM with `vectorlens.observe()`.

```python
import vectorlens

vectorlens.serve()                  # start dashboard on :7756 (non-blocking)
llm = ChatOpenAI(model="gpt-3.5-turbo")
llm = vectorlens.observe(llm)       # all subsequent calls are traced
```

For each query the dashboard shows:

1. Which documents were retrieved and their relevance scores
2. The exact context window sent to the LLM
3. The generated response
4. A grounding check — red flag if response claims facts not present in the context
5. A confidence score (0–1); anything below 0.7 is flagged

---

## Project Structure

```
fastapi-rag-hallucination-demo/
├── main.py              # FastAPI app — /query (broken) and /query-fixed endpoints
├── broken_rag.py        # Three standalone failure-mode demos
├── fixed_rag.py         # Corrected counterparts + RAG best practices
├── quickstart.sh        # One-command setup (Unix/macOS)
├── requirements.txt     # Pinned dependencies
├── .env.example         # Environment variable template
└── README.md
```

---

## RAG Best Practices (from `fixed_rag.py`)

| Practice | Why it matters |
|----------|---------------|
| Explicit grounding constraint in system prompt | Prevents LLM from silently using training-data knowledge |
| `k >= 5` retrieval | Single-document retrieval misses context for multi-faceted queries |
| Relevance thresholding | If top-k scores are weak, admit "not enough context" rather than fabricating |
| Citation requirement | Forces the LLM to ground each claim; VectorLens can verify inline |
| Dashboard monitoring | Catches regressions in grounding quality before users do |

---

## License

MIT

---

## See Also

- [VectorLens](https://github.com/Gustav-Proxi/vectorlens) — the hallucination debugger this demo is built around
- [LangChain docs](https://python.langchain.com/)
- [ChromaDB](https://www.trychroma.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
