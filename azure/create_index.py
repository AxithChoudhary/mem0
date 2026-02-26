"""
azure/create_index.py
──────────────────────
One-time script to create the Azure AI Search index for Mem0.
Run this ONCE before running demo.py.

Usage:
    python create_index.py
    python create_index.py --delete   # Delete and recreate the index
"""

import os
import sys
import json
import requests
from dotenv import load_dotenv

load_dotenv()

SEARCH_SERVICE_NAME = os.getenv("AZURE_SEARCH_SERVICE_NAME")
SEARCH_API_KEY      = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME          = os.getenv("AZURE_SEARCH_INDEX_NAME", "mem0-index")
API_VERSION         = "2023-11-01"

BASE_URL = f"https://{SEARCH_SERVICE_NAME}.search.windows.net"
HEADERS  = {
    "Content-Type": "application/json",
    "api-key": SEARCH_API_KEY,
}


def index_exists() -> bool:
    url = f"{BASE_URL}/indexes/{INDEX_NAME}?api-version={API_VERSION}"
    response = requests.get(url, headers=HEADERS)
    return response.status_code == 200


def delete_index():
    url = f"{BASE_URL}/indexes/{INDEX_NAME}?api-version={API_VERSION}"
    response = requests.delete(url, headers=HEADERS)
    if response.status_code == 204:
        print(f"  🗑️  Deleted existing index '{INDEX_NAME}'")
    else:
        print(f"  ⚠️  Could not delete index: {response.status_code} {response.text}")


def create_index():
    schema_path = os.path.join(os.path.dirname(__file__), "index_schema.json")
    with open(schema_path) as f:
        schema = json.load(f)

    # Ensure the index name in schema matches the env var
    schema["name"] = INDEX_NAME

    url = f"{BASE_URL}/indexes?api-version={API_VERSION}"
    response = requests.post(url, headers=HEADERS, json=schema)

    if response.status_code == 201:
        print(f"  ✅ Index '{INDEX_NAME}' created successfully!")
    else:
        print(f"  ❌ Failed to create index: {response.status_code}")
        print(f"     {response.text}")
        sys.exit(1)


if __name__ == "__main__":
    print(f"\n🔍 Azure AI Search: {SEARCH_SERVICE_NAME}")
    print(f"📑 Index name: {INDEX_NAME}\n")

    if not SEARCH_SERVICE_NAME or not SEARCH_API_KEY:
        print("❌ Missing AZURE_SEARCH_SERVICE_NAME or AZURE_SEARCH_KEY in .env")
        sys.exit(1)

    if "--delete" in sys.argv and index_exists():
        delete_index()

    if index_exists():
        print(f"ℹ️  Index '{INDEX_NAME}' already exists. Nothing to do.")
        print("   Run with --delete to recreate it.\n")
    else:
        print(f"Creating index '{INDEX_NAME}'...")
        create_index()
        print("\n✅ Done! You can now run demo.py\n")
