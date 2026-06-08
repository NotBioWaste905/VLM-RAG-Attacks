# Simple RAG Baseline

A very simple RAG (Retrieval-Augmented Generation) baseline implementation using:
- **LangChain** - Framework for LLM applications
- **FAISS** - In-memory vector store for document embeddings
- **Ollama** - Local LLM inference with `qwen2.5` model

## Setup

1. Make sure Ollama is installed and running:
   ```bash
   # Install Ollama (if not already installed)
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Pull the qwen2.5 model
   ollama pull qwen2.5
   ```

2. Install dependencies:
   ```bash
   pip install -e .
   ```

## Usage

Run the example:
```bash
python main.py
```

## Custom Usage

```python
from main import SimpleRAG

# Initialize RAG system
rag = SimpleRAG(model_name="qwen2.5")

# Add documents
documents = [
    "Your document text here...",
    "Another document...",
]

rag.add_documents(documents)

# Query
result = rag.query("Your question here?")
print(result["answer"])
```

