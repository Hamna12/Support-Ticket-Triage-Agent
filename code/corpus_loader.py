"""
corpus_loader.py
Loads the pre-downloaded support corpus from data/{claude,hackerrank,visa}/.
Each subfolder may contain .txt, .md, .html, or .json files.
Returns a unified list of Document dicts.
"""

import os
import json
import re
from pathlib import Path

# Map folder names → canonical domain labels
DOMAIN_MAP = {
    "claude": "Claude",
    "hackerrank": "HackerRank",
    "visa": "Visa",
}


def _clean(text: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _read_file(path: Path) -> str:
    """Read any text file, return clean string."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix in (".html", ".htm"):
            raw = _clean(raw)
        return raw.strip()
    except Exception:
        return ""


def load_corpus(data_dir: str) -> list[dict]:
    """
    Walk data/{claude,hackerrank,visa}/ and load all documents.

    Returns list of:
        {
            "domain":   "Claude" | "HackerRank" | "Visa",
            "source":   relative file path (str),
            "title":    filename stem,
            "text":     full document text,
            "chunk":    same as text (chunking handled by retrieval layer),
        }
    """
    data_path = Path(data_dir)
    documents: list[dict] = []

    for folder_name, domain_label in DOMAIN_MAP.items():
        folder = data_path / folder_name
        if not folder.exists():
            print(f"  [corpus] WARNING: {folder} not found — skipping")
            continue

        files = list(folder.rglob("*"))
        count = 0
        for f in files:
            if not f.is_file():
                continue
            if f.suffix.lower() not in (".txt", ".md", ".html", ".htm", ".json", ".csv"):
                continue

            text = _read_file(f)
            if not text or len(text) < 30:
                continue

            # For JSON files try to extract text fields
            if f.suffix == ".json":
                try:
                    data = json.loads(text)
                    if isinstance(data, list):
                        for item in data:
                            t = item.get("text", "") or item.get("content", "") or str(item)
                            if t:
                                documents.append({
                                    "domain": domain_label,
                                    "source": str(f.relative_to(data_path)),
                                    "title": f.stem,
                                    "text": _clean(t),
                                })
                                count += 1
                        continue
                    elif isinstance(data, dict):
                        text = data.get("text", "") or data.get("content", "") or json.dumps(data)
                        text = _clean(text)
                except Exception:
                    pass  # treat as plain text

            documents.append({
                "domain": domain_label,
                "source": str(f.relative_to(data_path)),
                "title": f.stem,
                "text": _clean(text),
            })
            count += 1

        print(f"  [corpus] {domain_label}: loaded {count} files from {folder}")

    print(f"  [corpus] Total documents: {len(documents)}")
    return documents


def chunk_documents(documents: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Split long documents into overlapping chunks for better retrieval.
    Short docs (<= chunk_size chars) are kept as-is.
    """
    chunks = []
    for doc in documents:
        text = doc["text"]
        if len(text) <= chunk_size:
            chunks.append(doc)
            continue

        # Chunk by sentences to avoid mid-sentence splits
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size // 5, len(words))  # ~5 chars/word
            chunk_text = " ".join(words[start:end])
            chunks.append({
                **doc,
                "text": chunk_text,
                "chunk_start": start,
            })
            start = end - overlap // 5  # overlap
            if start >= len(words) - 10:
                break

    return chunks