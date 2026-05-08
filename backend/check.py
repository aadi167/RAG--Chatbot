#!/usr/bin/env python3
"""
check.py — Run this BEFORE starting the server to catch config issues early.
Usage:  python check.py
"""

import os, sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
errors   = []
warnings = []

print("\n🔍 DocMind — Pre-flight Check\n" + "─" * 40)

# 1. .env file
env_path = BASE_DIR / ".env"
if env_path.exists():
    print(f"✓ .env found at {env_path}")
    from dotenv import load_dotenv
    load_dotenv(env_path)
else:
    errors.append(f".env not found at {env_path}  →  cp .env.example ../.env and fill in API keys")

# 2. API key
provider = os.getenv("LLM_PROVIDER", "openai").lower()
if provider == "gemini":
    key = os.getenv("GOOGLE_API_KEY", "")
    label = "GOOGLE_API_KEY"
else:
    key = os.getenv("OPENAI_API_KEY", "")
    label = "OPENAI_API_KEY"

if not key or key.startswith("sk-...") or key == "AIza...":
    errors.append(f"{label} is missing or still a placeholder in .env")
else:
    print(f"✓ {label} set ({key[:8]}…)")

# 3. Directories
for subdir in ["data/uploads", "data/chroma_db"]:
    path = BASE_DIR / subdir
    path.mkdir(parents=True, exist_ok=True)
    print(f"✓ Directory ready: {path}")

# 4. Required packages
packages = [
    ("fastapi",             "fastapi"),
    ("uvicorn",             "uvicorn"),
    ("langchain",           "langchain"),
    ("langchain_chroma",    "langchain-chroma"),
    ("langchain_openai",    "langchain-openai"),
    ("langchain_google_genai", "langchain-google-genai"),
    ("chromadb",            "chromadb"),
    ("pdfplumber",          "pdfplumber"),
    ("dotenv",              "python-dotenv"),
]
missing = []
for import_name, pkg_name in packages:
    try:
        __import__(import_name)
        print(f"✓ {pkg_name}")
    except ImportError:
        missing.append(pkg_name)

if missing:
    errors.append(f"Missing packages: {', '.join(missing)}\n   Run: pip install {' '.join(missing)}")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
if errors:
    print(f"\n❌  {len(errors)} error(s) found:\n")
    for e in errors:
        print(f"   • {e}\n")
    sys.exit(1)
else:
    print("\n✅  All checks passed! Start the server with:\n")
    print("   python main.py\n")
