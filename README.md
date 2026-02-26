# mem0-backends

Example scripts for integrating **Mem0** with three different vector storage backends.

Companion code for the Medium article: *"Giving Your AI a Brain: Long-Term Memory for RAG Apps with Mem0"* [Link Text](https://medium.com/@axithchoudhary18/giving-your-ai-a-brain-long-term-memory-for-rag-apps-with-mem0-acb85f5f9c39)

---

## Folder Structure

```
mem0-backends/
├── in_memory/
│   └── demo.py              # Zero-config, no external services needed
├── faiss/
│   ├── demo.py              # FAISS local disk-persisted storage
│   └── requirements.txt
├── azure/
│   ├── demo.py              # Azure AI Search + Azure OpenAI
│   ├── create_index.py      # Script to create the Azure AI Search index
│   ├── index_schema.json    # Azure AI Search index schema
│   └── requirements.txt
├── shared/
│   └── mem0_manager.py      # Reusable Mem0Manager class (backend-agnostic)
├── .env.example
└── README.md
```

---

## Quick Start

### Option 1: In-Memory (no setup)
```bash
cd in_memory
pip install mem0ai openai
python demo.py
```

### Option 2: FAISS
```bash
cd faiss
pip install -r requirements.txt
# Add your OpenAI key to .env
python demo.py
```

### Option 3: Azure AI Search
```bash
cd azure
pip install -r requirements.txt
# Fill in your Azure credentials in .env
python create_index.py   # Run once to create the index
python demo.py
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your values.

```bash
cp .env.example .env
```

---

## Which Backend Should I Use?

| Backend | Best For | Persists |
|---------|----------|----------|
| In-Memory | Dev, prototyping, testing | ❌ |
| FAISS | Self-hosted, no cloud needed | ✅ |
| Azure AI Search | Production, enterprise, multi-user | ✅ |
