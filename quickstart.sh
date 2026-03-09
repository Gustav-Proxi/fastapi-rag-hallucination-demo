#!/bin/bash
# Quick start script for RAG Hallucination Demo

set -e

echo "=================================================="
echo "FastAPI RAG Hallucination Demo - Quick Start"
echo "=================================================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed"
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"
echo ""

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "Activating virtual environment..."
source venv/bin/activate

echo "✓ Virtual environment activated"
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Check for .env
if [ ! -f ".env" ]; then
    echo "⚠️  .env file not found!"
    echo "   Copying .env.example to .env"
    cp .env.example .env
    echo "   ⚠️  Edit .env and add your OPENAI_API_KEY"
    echo "      Then run: python main.py"
else
    echo "✓ .env file exists"
fi

echo ""
echo "=================================================="
echo "Setup complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "  1. Edit .env and add your OpenAI API key"
echo "  2. Run: python main.py"
echo "  3. Open http://127.0.0.1:8000/docs for API docs"
echo "  4. Query endpoint: POST http://127.0.0.1:8000/query"
echo "  5. Watch VectorLens dashboard: http://127.0.0.1:7756"
echo ""
echo "Try these queries:"
echo '  curl -X POST http://127.0.0.1:8000/query \'
echo '    -H "Content-Type: application/json" \'
echo '    -d '"'"'{"query": "When was Python first released?"}'"'"
echo ""
