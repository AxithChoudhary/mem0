"""
azure/demo.py
─────────────
Mem0 with Azure AI Search + Azure OpenAI.
Production-grade, multi-user, fully managed.

Prerequisites:
    1. Run create_index.py first to set up the Azure AI Search index
    2. Fill in all Azure credentials in .env

Install:
    pip install -r requirements.txt
"""

import os
from mem0 import Memory
from dotenv import load_dotenv

load_dotenv()

# ── Azure config ──────────────────────────────────────────────────────────────
config = {
    "vector_store": {
        "provider": "azure_ai_search",
        "config": {
            "api_key":              os.getenv("AZURE_SEARCH_KEY"),
            "collection_name":      os.getenv("AZURE_SEARCH_INDEX_NAME", "mem0-index"),
            "service_name":         os.getenv("AZURE_SEARCH_SERVICE_NAME"),
            "embedding_model_dims": 1536,
        }
    },
    "embedder": {
        "provider": "azure_openai",
        "config": {
            "model":          os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"),
            "embedding_dims": 1536,
            "azure_kwargs": {
                "api_version":       os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                "azure_deployment":  os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"),
                "azure_endpoint":    os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_key":           os.getenv("AZURE_OPENAI_API_KEY"),
            },
        }
    },
    "llm": {
        "provider": "azure_openai",
        "config": {
            "model":       os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4o-mini"),
            "temperature": 0.1,
            "max_tokens":  2000,
            "azure_kwargs": {
                "azure_deployment": os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4o-mini"),
                "api_version":      os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                "azure_endpoint":   os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_key":          os.getenv("AZURE_OPENAI_API_KEY"),
            },
        }
    },
    "version": "v1.1",
}

print("🔵 Connecting to Azure AI Search...")
memory = Memory.from_config(config)
print("✅ Connected!\n")

# ─────────────────────────────────────────────────────────────────────────────
# Simulate multiple users — this is where Azure shines
# ─────────────────────────────────────────────────────────────────────────────
USERS = {
    "alice": [
        {
            "messages": [
                {"role": "user",      "content": "I'm a data scientist working in retail analytics."},
                {"role": "assistant", "content": "Great! What kinds of problems are you solving?"},
            ]
        },
        {
            "messages": [
                {"role": "user",      "content": "I mostly work with Python and use pandas and scikit-learn."},
                {"role": "assistant", "content": "Nice stack for retail analytics!"},
            ]
        },
    ],
    "bob": [
        {
            "messages": [
                {"role": "user",      "content": "I run a SaaS startup and I'm worried about churn."},
                {"role": "assistant", "content": "Churn is a critical metric. What's your current churn rate?"},
            ]
        },
        {
            "messages": [
                {"role": "user",      "content": "We've tried email campaigns but nothing has worked so far."},
                {"role": "assistant", "content": "Email alone is rarely enough. Let's explore other retention strategies."},
            ]
        },
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. ADD MEMORIES FOR MULTIPLE USERS
# ─────────────────────────────────────────────────────────────────────────────
print("📝 Storing memories for multiple users...\n")

for user_id, conversations in USERS.items():
    for convo in conversations:
        memory.add(
            messages=convo["messages"],
            user_id=user_id,
            metadata={
                "source": "azure_demo",
                "app": "support_bot",
            }
        )
    print(f"  ✅ Stored {len(conversations)} memories for user: {user_id}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SEARCH — MEMORIES ARE ISOLATED PER USER
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔍 Searching memories (user isolation test)...\n")

query = "What technical tools does this person use?"

for user_id in USERS:
    results = memory.search(query=query, user_id=user_id, limit=5)
    results_list = results.get("results", results) if isinstance(results, dict) else results

    print(f"  👤 User: {user_id}")
    print(f"  Query: '{query}'")
    if results_list:
        for m in results_list:
            print(f"    → {m.get('memory', m)}")
    else:
        print("    → No relevant memories found")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# 3. ALL MEMORIES PER USER
# ─────────────────────────────────────────────────────────────────────────────
print("📋 All memories per user:\n")

for user_id in USERS:
    all_mem = memory.get_all(user_id=user_id)
    all_list = all_mem.get("results", all_mem) if isinstance(all_mem, dict) else all_mem
    print(f"  👤 {user_id} ({len(all_list)} memories):")
    for m in all_list:
        print(f"     - {m.get('memory', m)}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# 4. CLEANUP
# ─────────────────────────────────────────────────────────────────────────────
print("🗑️  Cleaning up demo memories...")
for user_id in USERS:
    memory.delete_all(user_id=user_id)
    print(f"  Deleted memories for {user_id}")

print("\n✅ Azure demo complete!")
print("💡 Unlike in-memory/FAISS, memories here persist in Azure AI Search")
print("   across different machines, containers, and deployments.\n")
