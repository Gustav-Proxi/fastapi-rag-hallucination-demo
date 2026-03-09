"""
FastAPI RAG Hallucination Demo

This app demonstrates:
- A simple RAG pipeline with ChromaDB
- Real hallucinations caused by missing system prompt
- VectorLens integration for catching hallucinations
- Live dashboard at http://127.0.0.1:7756

Run: python main.py
Then: curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d '{"query":"When was Python released?"}'
"""

import os
import json
from typing import Optional
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import chromadb

# Load environment variables
load_dotenv()

# Global state
_chromadb_collection = None
_llm = None
_vectorlens_started = False


def init_chromadb():
    """Initialize ChromaDB with sample Python documents."""
    client = chromadb.EphemeralClient()

    documents = [
        "Python is a high-level, interpreted programming language created by Guido van Rossum.",
        "Python emphasizes code readability and simplicity, using indentation for block structure.",
        "Python 3.11 was released in October 2022 with performance improvements and better error messages.",
        "Python 2 reached end-of-life on January 1, 2020. All users should migrate to Python 3.",
        "The Python Package Index (PyPI) hosts over 400,000 packages for extended functionality.",
        "Python is commonly used for web development, data science, AI, automation, and scripting.",
        "FastAPI is a modern Python web framework for building REST APIs with automatic documentation.",
        "ChromaDB is a vector database for semantic search and retrieval of documents.",
        "LangChain provides tools for building applications with large language models.",
        "Machine learning libraries like scikit-learn, TensorFlow, and PyTorch are popular in Python.",
    ]

    collection = client.get_or_create_collection(
        name="python_docs",
        metadata={"hnsw:space": "cosine"}
    )

    # Clear and repopulate
    try:
        collection.delete(where={})
    except Exception:
        pass

    for i, doc in enumerate(documents):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[doc],
            metadatas=[{"source": f"document_{i}"}]
        )

    return collection


def init_llm():
    """Initialize OpenAI LLM."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment")
    return ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=api_key)


def setup_vectorlens():
    """
    Initialize VectorLens for observability.

    VectorLens hooks into LLM calls and records traces to a dashboard.
    Dashboard runs on http://127.0.0.1:7756
    """
    try:
        import vectorlens

        # Start the dashboard (non-blocking)
        vectorlens.serve()

        # Wrap the LLM so all calls are traced
        global _llm
        _llm = vectorlens.observe(_llm)

        return True
    except ImportError:
        print("⚠️  VectorLens not installed. Install with: pip install vectorlens")
        print("   Without it, the dashboard won't work, but RAG will still function.")
        return False
    except Exception as e:
        print(f"⚠️  VectorLens setup failed: {e}")
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifecycle hooks."""
    print("\n" + "="*70)
    print("Starting RAG Hallucination Demo...")
    print("="*70)

    global _chromadb_collection, _llm, _vectorlens_started

    # Initialize
    _chromadb_collection = init_chromadb()
    print(f"✓ ChromaDB initialized with 10 sample documents")

    _llm = init_llm()
    print(f"✓ OpenAI LLM initialized (model: gpt-3.5-turbo)")

    # Try to start VectorLens
    _vectorlens_started = setup_vectorlens()
    if _vectorlens_started:
        print(f"✓ VectorLens dashboard started at http://127.0.0.1:7756")
    else:
        print(f"⚠️  VectorLens not available (optional)")

    print("\n" + "="*70)
    print("FastAPI Server Ready")
    print("="*70)
    print(f"\nEndpoints:")
    print(f"  POST /query          — Query the RAG system")
    print(f"  GET  /docs           — Interactive API docs (Swagger)")
    print(f"  GET  /health         — Health check")
    if _vectorlens_started:
        print(f"\nDashboard:")
        print(f"  http://127.0.0.1:7756  — VectorLens live traces")
    print(f"\nExample query:")
    print(f"  curl -X POST http://127.0.0.1:8000/query \\")
    print(f"    -H 'Content-Type: application/json' \\")
    print(f"    -d '{{\"query\": \"When was Python first released?\"}}'")
    print("\n" + "="*70 + "\n")

    yield

    print("\n✓ Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="RAG Hallucination Demo",
    description="See why RAG systems hallucinate and how VectorLens catches them",
    version="1.0.0",
    lifespan=lifespan
)


# Request/Response models
class QueryRequest(BaseModel):
    query: str
    k: int = 5  # Number of documents to retrieve


class QueryResponse(BaseModel):
    query: str
    retrieved_documents: list[str]
    retrieved_scores: list[float]
    answer: str
    mode: str  # "broken" or "fixed"


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "chromadb": _chromadb_collection is not None,
        "llm": _llm is not None,
        "vectorlens": _vectorlens_started
    }


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system.

    This endpoint demonstrates BROKEN RAG (no grounding constraint).
    The LLM can hallucinate facts outside the retrieved context.

    Watch the VectorLens dashboard to see hallucinations being caught!
    """
    if not _chromadb_collection or not _llm:
        raise HTTPException(status_code=500, detail="System not initialized")

    # Retrieve context
    results = _chromadb_collection.query(
        query_texts=[request.query],
        n_results=request.k
    )

    retrieved_docs = results["documents"][0] if results["documents"] else []
    retrieved_scores = results["distances"][0] if results["distances"] else []

    context = "\n".join(retrieved_docs)

    # BROKEN PROMPT: No grounding constraint
    # The LLM is NOT forced to use only the context
    broken_prompt = """You are a helpful assistant answering questions about Python and programming tools.

Context from documents:
{context}

Question: {question}

Provide a helpful answer:"""

    prompt = PromptTemplate(
        template=broken_prompt,
        input_variables=["context", "question"]
    )

    chain = prompt | _llm

    try:
        response = chain.invoke({
            "context": context,
            "question": request.query
        })
        answer = response.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return QueryResponse(
        query=request.query,
        retrieved_documents=retrieved_docs,
        retrieved_scores=[float(s) for s in retrieved_scores],
        answer=answer,
        mode="broken (no grounding constraint)"
    )


@app.post("/query-fixed", response_model=QueryResponse)
async def query_rag_fixed(request: QueryRequest):
    """
    Query the RAG system with FIXED implementation.

    This endpoint enforces grounding with a proper system prompt.
    The LLM must answer from context or admit "I don't know".

    Compare responses with /query to see the improvement!
    """
    if not _chromadb_collection or not _llm:
        raise HTTPException(status_code=500, detail="System not initialized")

    # Retrieve context
    results = _chromadb_collection.query(
        query_texts=[request.query],
        n_results=request.k
    )

    retrieved_docs = results["documents"][0] if results["documents"] else []
    retrieved_scores = results["distances"][0] if results["distances"] else []

    context = "\n".join(retrieved_docs)

    # FIXED PROMPT: Strict grounding constraint
    # The LLM MUST answer from context or say "I don't know"
    fixed_prompt = """You are a helpful assistant. Answer ONLY based on the provided context.

CRITICAL RULES:
1. If the answer is in the context, provide it with citations.
2. If the answer is NOT in the context, respond: "I don't have this information in the provided documents."
3. Never use external knowledge or training data to answer.

Context from documents:
{context}

Question: {question}

Answer (grounded in context only):"""

    prompt = PromptTemplate(
        template=fixed_prompt,
        input_variables=["context", "question"]
    )

    chain = prompt | _llm

    try:
        response = chain.invoke({
            "context": context,
            "question": request.query
        })
        answer = response.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return QueryResponse(
        query=request.query,
        retrieved_documents=retrieved_docs,
        retrieved_scores=[float(s) for s in retrieved_scores],
        answer=answer,
        mode="fixed (strict grounding constraint)"
    )


@app.get("/examples")
async def examples():
    """Return example queries to demonstrate hallucinations."""
    return {
        "description": "Try these queries to see hallucinations",
        "queries": [
            "When was Python first released?",
            "What are the differences between Python 2 and 3?",
            "How does Python compare to Rust for systems programming?",
            "What is the Python Package Index?",
            "Which machine learning libraries work with Python?",
            "Why is FastAPI fast?",
        ],
        "instructions": {
            "broken": "POST /query with query from above",
            "fixed": "POST /query-fixed to see grounded answers",
            "compare": "Compare /query vs /query-fixed responses for same question"
        }
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("FASTAPI_HOST", "127.0.0.1")
    port = int(os.getenv("FASTAPI_PORT", "8000"))

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )
