"""
shared/mem0_manager.py
────────────────────────
A reusable, backend-agnostic Mem0Manager class.
Pass in a config dict to swap between in-memory, FAISS, or Azure backends.

Usage:
    from shared.mem0_manager import Mem0Manager, get_inmemory_config, get_faiss_config, get_azure_config

    manager = Mem0Manager(config=get_azure_config())
    manager.add(messages, user_id="user_123")
    results = manager.search("what does this user sell?", user_id="user_123")
"""

from mem0 import Memory
from typing import List, Dict, Optional
import os
import time


# ── Config Factories ──────────────────────────────────────────────────────────

def get_inmemory_config(openai_api_key: Optional[str] = None) -> dict:
    """
    Zero-setup in-memory config.
    Memories are lost when the process exits.
    """
    api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
    return {
        "llm": {
            "provider": "openai",
            "config": {"model": "gpt-4o-mini", "api_key": api_key}
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": "text-embedding-3-small", "api_key": api_key}
        }
    }


def get_faiss_config(
    faiss_path: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> dict:
    """
    FAISS local disk-persisted config.
    Memories survive restarts. No cloud needed.
    """
    api_key   = openai_api_key or os.getenv("OPENAI_API_KEY")
    store_path = faiss_path or os.getenv("FAISS_STORE_PATH", "./mem0_faiss_store")
    return {
        "vector_store": {
            "provider": "faiss",
            "config": {"path": store_path, "embedding_model_dims": 1536}
        },
        "llm": {
            "provider": "openai",
            "config": {"model": "gpt-4o-mini", "api_key": api_key}
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": "text-embedding-3-small", "api_key": api_key}
        }
    }


def get_azure_config(
    search_key: Optional[str] = None,
    search_service_name: Optional[str] = None,
    index_name: Optional[str] = None,
    azure_openai_key: Optional[str] = None,
    azure_openai_endpoint: Optional[str] = None,
    embedding_deployment: Optional[str] = None,
    llm_deployment: Optional[str] = None,
    api_version: str = "2024-10-21",
) -> dict:
    """
    Azure AI Search + Azure OpenAI config.
    Production-grade, multi-user, fully managed.
    """
    return {
        "vector_store": {
            "provider": "azure_ai_search",
            "config": {
                "api_key":              search_key or os.getenv("AZURE_SEARCH_KEY"),
                "collection_name":      index_name or os.getenv("AZURE_SEARCH_INDEX_NAME", "mem0-index"),
                "service_name":         search_service_name or os.getenv("AZURE_SEARCH_SERVICE_NAME"),
                "embedding_model_dims": 1536,
            }
        },
        "embedder": {
            "provider": "azure_openai",
            "config": {
                "model":          embedding_deployment or os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"),
                "embedding_dims": 1536,
                "azure_kwargs": {
                    "api_version":      api_version,
                    "azure_deployment": embedding_deployment or os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"),
                    "azure_endpoint":   azure_openai_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT"),
                    "api_key":          azure_openai_key or os.getenv("AZURE_OPENAI_API_KEY"),
                },
            }
        },
        "llm": {
            "provider": "azure_openai",
            "config": {
                "model":       llm_deployment or os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4o-mini"),
                "temperature": 0.1,
                "max_tokens":  2000,
                "azure_kwargs": {
                    "azure_deployment": llm_deployment or os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4o-mini"),
                    "api_version":      api_version,
                    "azure_endpoint":   azure_openai_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT"),
                    "api_key":          azure_openai_key or os.getenv("AZURE_OPENAI_API_KEY"),
                },
            }
        },
        "version": "v1.1",
    }


# ── Manager Class ─────────────────────────────────────────────────────────────

class Mem0Manager:
    """
    Backend-agnostic wrapper around Mem0.
    Handles response format differences across Mem0 versions.

    Example:
        manager = Mem0Manager(config=get_azure_config())
        manager.add([{"role": "user", "content": "..."}], user_id="u1")
        results = manager.search("...", user_id="u1")
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Args:
            config: Mem0 config dict. Defaults to in-memory if not provided.
        """
        if config:
            self.memory = Memory.from_config(config)
        else:
            self.memory = Memory()  # zero-config in-memory fallback

    # ── Write ─────────────────────────────────────────────────────────────────

    def add(
        self,
        messages: List[Dict[str, str]],
        user_id: str,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Store a conversation as memory.

        Args:
            messages:  List of {"role": "user"|"assistant", "content": "..."}
            user_id:   Unique identifier for the user
            metadata:  Optional dict (e.g. session_id, source, row_keys)
        """
        return self.memory.add(
            messages=messages,
            user_id=user_id,
            metadata={
                "timestamp": time.time(),
                **(metadata or {}),
            }
        )

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        user_id: str,
        limit: int = 10,
    ) -> List[Dict]:
        """
        Search for memories relevant to a query.

        Returns:
            List of memory dicts with keys: memory, score, created_at, metadata
        """
        raw = self.memory.search(query=query, user_id=user_id, limit=limit)
        return self._unwrap(raw)

    def get_all(self, user_id: str) -> List[Dict]:
        """Return all stored memories for a user."""
        raw = self.memory.get_all(user_id=user_id)
        return self._unwrap(raw)

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete(self, memory_id: str) -> bool:
        """Delete a single memory by its ID."""
        self.memory.delete(memory_id=memory_id)
        return True

    def delete_all(self, user_id: str):
        """Delete all memories for a user (useful for GDPR/cleanup)."""
        self.memory.delete_all(user_id=user_id)

    def delete_by_metadata_key(
        self,
        user_id: str,
        metadata_key: str,
        metadata_values: List[str],
    ) -> Dict:
        """
        Delete or update memories that reference specific metadata values.

        Useful for cleaning up memories when a source document is deleted.
        If a memory references multiple values and only some are deleted,
        the metadata is updated rather than the memory being fully deleted.

        Args:
            user_id:         The user whose memories to scan
            metadata_key:    The metadata field to check (e.g. "row_keys", "source")
            metadata_values: The values to remove

        Returns:
            {"deleted": [...memory_ids], "updated": [...memory_ids]}
        """
        deleted, updated = [], []
        target_set = set(metadata_values)

        for mem in self.get_all(user_id=user_id):
            mem_id  = mem.get("id")
            meta    = mem.get("metadata") or {}
            value   = meta.get(metadata_key)

            if not mem_id or not value:
                continue

            # Handle list-type metadata (e.g. row_keys: ["key1", "key2"])
            if isinstance(value, list):
                existing = set(value)
                overlap  = existing & target_set
                if not overlap:
                    continue
                remaining = existing - target_set
                if not remaining:
                    self.delete(mem_id)
                    deleted.append(mem_id)
                else:
                    self.memory.update(
                        memory_id=mem_id,
                        data={"metadata": {**meta, metadata_key: list(remaining)}}
                    )
                    updated.append(mem_id)

            # Handle scalar metadata (e.g. row_key: "key1")
            elif value in target_set:
                self.delete(mem_id)
                deleted.append(mem_id)

        return {"deleted": deleted, "updated": updated}

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _unwrap(raw) -> List[Dict]:
        """Normalise Mem0 response across versions (list vs {"results": [...]})."""
        if isinstance(raw, dict) and "results" in raw:
            return raw["results"]
        if isinstance(raw, list):
            return raw
        return []
