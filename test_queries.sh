#!/bin/bash
# Test queries to demonstrate RAG hallucinations

API_URL="http://127.0.0.1:8000"
VECTORLENS_URL="http://127.0.0.1:7756"

echo "======================================================"
echo "RAG Hallucination Demo - Test Queries"
echo "======================================================"
echo ""
echo "Make sure the server is running:"
echo "  python main.py"
echo ""
echo "VectorLens dashboard: $VECTORLENS_URL"
echo ""

# Function to test a query
test_query() {
    local query="$1"
    local mode="$2"
    local endpoint="${API_URL}/query"

    if [ "$mode" = "fixed" ]; then
        endpoint="${API_URL}/query-fixed"
    fi

    echo "Query: $query"
    echo "Mode: $mode"
    echo "Endpoint: $endpoint"
    echo "---"

    curl -s -X POST "$endpoint" \
        -H "Content-Type: application/json" \
        -d "{\"query\": \"$query\", \"k\": 5}" | python3 -m json.tool

    echo ""
    echo ""
}

# Test 1: Hallucination - LLM makes up a date
echo "TEST 1: No Grounding (LLM invents facts)"
echo "======================================================"
test_query "When was Python first released?" "broken"
test_query "When was Python first released?" "fixed"

# Test 2: Retriever miss
echo ""
echo "TEST 2: Incomplete Context (Topic not in docs)"
echo "======================================================"
test_query "How does Python compare to Rust for systems programming?" "broken"
test_query "How does Python compare to Rust for systems programming?" "fixed"

# Test 3: Good question (should work in both)
echo ""
echo "TEST 3: Good Question (Works in both modes)"
echo "======================================================"
test_query "What is the Python Package Index?" "broken"
test_query "What is the Python Package Index?" "fixed"

# Test 4: Python 2 vs 3
echo ""
echo "TEST 4: Python 2 vs 3 Differences"
echo "======================================================"
test_query "What are the differences between Python 2 and 3?" "broken"
test_query "What are the differences between Python 2 and 3?" "fixed"

echo ""
echo "======================================================"
echo "Tests complete!"
echo "Check VectorLens dashboard at: $VECTORLENS_URL"
echo "======================================================"
