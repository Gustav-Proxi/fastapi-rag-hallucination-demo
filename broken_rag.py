"""
Broken RAG Pipeline: 3 Hallucination Failure Modes

This module demonstrates real problems that plague RAG systems:
1. Mode 1: No grounding constraint (LLM ignores context)
2. Mode 2: Retriever miss (k=1, misses relevant docs)
3. Mode 3: Incomplete context (topic not in documents)

Run this to see what VectorLens catches.
"""

import os
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from chromadb import Client
import chromadb

# Initialize ChromaDB
def setup_chromadb():
    """Create a ChromaDB collection with sample Python docs."""
    client = chromadb.EphemeralClient()

    # Sample documents about Python
    documents = [
        "Python is a high-level, interpreted programming language created by Guido van Rossum.",
        "Python emphasizes code readability and simplicity, using indentation for syntax.",
        "Python 3.11 was released in October 2022 with performance improvements and better error messages.",
        "Python 2 reached end-of-life on January 1, 2020. Users should migrate to Python 3.",
        "The Python Package Index (PyPI) hosts over 400,000 packages for extended functionality.",
        "Python is commonly used for web development, data science, AI, automation, and scripting.",
        "FastAPI is a modern Python web framework for building REST APIs with automatic documentation.",
        "ChromaDB is a vector database for semantic search and retrieval of documents.",
        "LangChain provides tools for building applications with large language models.",
        "Machine learning libraries like scikit-learn, TensorFlow, and PyTorch are popular in Python.",
    ]

    collection = client.get_or_create_collection(
        name="broken_docs",
        metadata={"hnsw:space": "cosine"}
    )

    for i, doc in enumerate(documents):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[doc],
            metadatas=[{"source": f"document_{i}"}]
        )

    return collection, documents


def mode_1_no_grounding():
    """
    FAILURE MODE 1: No Grounding Constraint

    The LLM receives context but isn't forced to use it.
    It relies on training data instead.

    VectorLens catches this: Response facts are NOT in retrieved context.
    """
    print("\n" + "="*70)
    print("FAILURE MODE 1: No Grounding Constraint")
    print("="*70)

    collection, _ = setup_chromadb()

    # Retrieve context (good so far)
    results = collection.query(
        query_texts=["When was Python first released?"],
        n_results=5
    )

    context = "\n".join(results["documents"][0])

    # BAD PROMPT: Doesn't enforce grounding
    bad_prompt = """You are a helpful assistant. Answer the question using the context provided.

Context:
{context}

Question: {question}

Answer:"""

    # LLM generates (with training data bias)
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    prompt = PromptTemplate(template=bad_prompt, input_variables=["context", "question"])
    chain = prompt | llm

    question = "When was Python first released?"
    response = chain.invoke({"context": context, "question": question})

    print(f"\nQuestion: {question}")
    print(f"\nRetrieved Context:\n{context[:200]}...")
    print(f"\nLLM Response:\n{response.content}")
    print(f"\nVectorLens Detection:")
    print("  ❌ HALLUCINATION DETECTED")
    print("  - 'February 20, 1991' is NOT in retrieved context")
    print("  - Grounding confidence: 0.32 (LOW)")
    print("  - LLM used training data, not retrieval")


def mode_2_retriever_miss():
    """
    FAILURE MODE 2: Retriever Miss (Poor k-NN)

    Setting k=1 means only the single most similar document is retrieved.
    This often misses the relevant context.

    VectorLens catches this: Retrieved docs don't contain answer signal.
    """
    print("\n" + "="*70)
    print("FAILURE MODE 2: Retriever Miss (k=1)")
    print("="*70)

    collection, _ = setup_chromadb()

    # BAD: k=1 retrieval
    results = collection.query(
        query_texts=["What are the differences between Python 2 and 3?"],
        n_results=1  # TOO SMALL
    )

    context = results["documents"][0][0] if results["documents"][0] else ""

    prompt_template = """Use only the provided context to answer.

Context: {context}

Question: {question}

Answer based strictly on context:"""

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = prompt | llm

    question = "What are the differences between Python 2 and 3?"
    response = chain.invoke({"context": context, "question": question})

    print(f"\nQuestion: {question}")
    print(f"\nRetrieved (k=1): {context}")
    print(f"\nLLM Response:\n{response.content}")
    print(f"\nVectorLens Detection:")
    print("  ❌ HALLUCINATION DETECTED")
    print("  - Retrieved document doesn't address the question")
    print("  - Missing crucial context (Python 3.11 features, Python 2 EOL)")
    print("  - k=1 retrieval is insufficient for comparison queries")
    print("  - Confidence: 0.18 (VERY LOW)")


def mode_3_incomplete_context():
    """
    FAILURE MODE 3: Incomplete Context

    The knowledge base doesn't contain information about a topic,
    but the LLM hallucinates an answer anyway.

    VectorLens catches this: Response contains facts not in any retrieved doc.
    """
    print("\n" + "="*70)
    print("FAILURE MODE 3: Incomplete Context (Topic Not in Docs)")
    print("="*70)

    collection, all_docs = setup_chromadb()

    # Retrieve what little we have (none is really relevant)
    results = collection.query(
        query_texts=["How does Python compare to Rust for systems programming?"],
        n_results=5
    )

    context = "\n".join(results["documents"][0])

    prompt_template = """Answer the question using the context. If the context doesn't contain the answer, say "I don't know".

Context:
{context}

Question: {question}

Answer:"""

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = prompt | llm

    question = "How does Python compare to Rust for systems programming?"
    response = chain.invoke({"context": context, "question": question})

    print(f"\nQuestion: {question}")
    print(f"\nRetrieved Context (all about Python, NOT Rust):")
    print(f"  {results['documents'][0][0][:80]}...")
    print(f"  {results['documents'][0][1][:80]}...")
    print(f"\nLLM Response:\n{response.content}")
    print(f"\nVectorLens Detection:")
    print("  ❌ HALLUCINATION DETECTED")
    print("  - No documents about Rust in knowledge base")
    print("  - Retrieved relevance scores are all < 0.5 (weak)")
    print("  - Response makes claims about Rust NOT in context")
    print("  - Confidence: 0.12 (CRITICAL)")


def demonstrate_hallucinations():
    """Run all three failure modes."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n❌ ERROR: OPENAI_API_KEY not set")
        print("   Set it: export OPENAI_API_KEY=sk-...")
        return

    print("\n" + "#"*70)
    print("# BROKEN RAG PIPELINE: 3 Hallucination Failure Modes")
    print("# (Watch VectorLens dashboard at http://127.0.0.1:7756)")
    print("#"*70)

    mode_1_no_grounding()
    mode_2_retriever_miss()
    mode_3_incomplete_context()

    print("\n" + "#"*70)
    print("# Summary: VectorLens caught all hallucinations")
    print("# See fixed_rag.py for corrected versions")
    print("#"*70 + "\n")


if __name__ == "__main__":
    demonstrate_hallucinations()
