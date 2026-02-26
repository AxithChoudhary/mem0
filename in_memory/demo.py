"""
in_memory/demo.py
─────────────────
Mem0 with zero-setup in-memory storage.
No database, no cloud, no config needed.
Perfect for local development and prototyping.

Install:
    pip install mem0ai openai python-dotenv
"""

import os
from mem0 import Memory
from dotenv import load_dotenv

load_dotenv()

# ── Option A: Absolute zero config (uses built-in SQLite + local vectors) ─────
# memory = Memory()

# ── Option B: Explicit in-memory config with OpenAI ──────────────────────────
config = {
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
            "model": "text-embedding-3-small",
            "api_key": os.getenv("OPENAI_API_KEY"),
        }
    }
    # No vector_store config = in-memory by default
}

memory = Memory.from_config(config)

USER_ID = "user_demo_001"

# ─────────────────────────────────────────────────────────────────────────────
# 1. ADD MEMORIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n📝 Adding memories...\n")

conversations = [
    {
        "messages": [
            {"role": "user",      "content": "I'm building a fintech startup focused on cross-border payments."},
            {"role": "assistant", "content": "Great! Cross-border payments is a growing space. What stack are you using?"},
        ]
    },
    {
        "messages": [
            {"role": "user",      "content": "I prefer code examples in Python. I find verbose explanations annoying."},
            {"role": "assistant", "content": "Got it — I'll keep things concise and code-first."},
        ]
    },
    {
        "messages": [
            {"role": "user",      "content": "I've already tried Stripe Connect and it doesn't support my use case."},
            {"role": "assistant", "content": "Understood. Let's explore alternatives like Adyen or Rapyd."},
        ]
    },
]

for convo in conversations:
    result = memory.add(
        messages=convo["messages"],
        user_id=USER_ID,
    )
    print(f"  ✅ Stored memory: {result}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SEARCH MEMORIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔍 Searching memories...\n")

query = "What payment tools has this user tried?"
results = memory.search(query=query, user_id=USER_ID, limit=5)

memories_list = results.get("results", results) if isinstance(results, dict) else results
print(f"  Query: '{query}'")
print(f"  Found {len(memories_list)} memories:")
for m in memories_list:
    print(f"    - {m.get('memory', m)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. GET ALL MEMORIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n📋 All stored memories:\n")

all_memories = memory.get_all(user_id=USER_ID)
all_list = all_memories.get("results", all_memories) if isinstance(all_memories, dict) else all_memories
for i, m in enumerate(all_list, 1):
    print(f"  {i}. {m.get('memory', m)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. DELETE ALL (cleanup)
# ─────────────────────────────────────────────────────────────────────────────
print("\n🗑️  Cleaning up...")
memory.delete_all(user_id=USER_ID)
print("  Deleted all memories for user.\n")

print("✅ In-memory demo complete!")
print("⚠️  Note: These memories are LOST when the script ends.")
print("   Switch to FAISS or Azure backend for persistence.\n")
