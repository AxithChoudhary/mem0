"""
faiss/demo.py
─────────────
Mem0 with FAISS for local, disk-persisted memory storage.
No cloud required. Memories survive restarts.

Install:
    pip install -r requirements.txt

Usage:
    python demo.py          # Run the full demo
    python demo.py --clear  # Wipe the FAISS store and start fresh
"""

import os
import sys
import shutil
from mem0 import Memory
from dotenv import load_dotenv

load_dotenv()

FAISS_PATH = os.getenv("FAISS_STORE_PATH", "./mem0_faiss_store")

# ── Optional: clear the FAISS store 
if "--clear" in sys.argv:
    if os.path.exists(FAISS_PATH):
        shutil.rmtree(FAISS_PATH)
        print(f"🗑️  Cleared FAISS store at {FAISS_PATH}\n")
    else:
        print("ℹ️  No FAISS store found to clear.\n")

# ── Config 
config = {
    "vector_store": {
        "provider": "faiss",
        "config": {
            "path": FAISS_PATH,
            "embedding_model_dims": 1536,
        }
    },
    "llm": {
        "provider": "openai",
        "config": {
            "model": "gpt-4o-mini",
            "api_key": os.getenv("OPENAI_API_KEY"),
        }
    },
    "embedder": {
        "provider": "openai",
        "config": {
            "model": "text-embedding-3-small",   # 1536-dim
            "api_key": os.getenv("OPENAI_API_KEY"),
        }
    }
}

print(f"🗂️  FAISS store path: {FAISS_PATH}")
memory = Memory.from_config(config)

USER_ID = "user_faiss_001"

# ─────────────────────────────────────────────────────────────────────────────
# 1. CHECK EXISTING MEMORIES (from a previous run)
# ─────────────────────────────────────────────────────────────────────────────
existing = memory.get_all(user_id=USER_ID)
existing_list = existing.get("results", existing) if isinstance(existing, dict) else existing

if existing_list:
    print(f"\n💾 Found {len(existing_list)} existing memories from a previous run:")
    for m in existing_list:
        print(f"   - {m.get('memory', m)}")
else:
    print("\n💾 No existing memories. Starting fresh.")

# ─────────────────────────────────────────────────────────────────────────────
# 2. ADD NEW MEMORIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n📝 Adding new memories...\n")

new_conversations = [
    {
        "messages": [
            {"role": "user",      "content": "I run an e-commerce store selling handmade furniture."},
            {"role": "assistant", "content": "That's a great niche! How are you managing your inventory?"},
        ]
    },
    {
        "messages": [
            {"role": "user",      "content": "My biggest challenge is dealing with high return rates for large items."},
            {"role": "assistant", "content": "Returns on large items are tricky. Let's look at some strategies..."},
        ]
    },
]

for convo in new_conversations:
    result = memory.add(
        messages=convo["messages"],
        user_id=USER_ID,
        metadata={"source": "faiss_demo"}
    )
    print(f"  ✅ Memory added")

# ─────────────────────────────────────────────────────────────────────────────
# 3. SEARCH
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔍 Searching memories...\n")

query = "What does this user sell and what are their pain points?"
results = memory.search(query=query, user_id=USER_ID, limit=5)
results_list = results.get("results", results) if isinstance(results, dict) else results

print(f"  Query: '{query}'")
print(f"  Found {len(results_list)} relevant memories:")
for m in results_list:
    score = m.get("score", "N/A")
    print(f"    [{score:.3f}] {m.get('memory', m)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SHOW ALL MEMORIES (including from previous runs)
# ─────────────────────────────────────────────────────────────────────────────
print("\n📋 All memories for this user:\n")
all_memories = memory.get_all(user_id=USER_ID)
all_list = all_memories.get("results", all_memories) if isinstance(all_memories, dict) else all_memories
for i, m in enumerate(all_list, 1):
    print(f"  {i}. {m.get('memory', m)}")

print(f"\n✅ FAISS demo complete!")
print(f"💾 Memories saved to: {FAISS_PATH}")
print(f"   Run again to see memories persisted from this session.")
print(f"   Run with --clear to reset.\n")
