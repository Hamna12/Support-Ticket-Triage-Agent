"""
retriever.py
TF-IDF retrieval engine over the pre-loaded corpus chunks.
Supports optional domain filtering when the ticket's company is known.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import Optional


class Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._texts = [c["text"] for c in chunks]
        print(f"  [retriever] Building TF-IDF index over {len(chunks)} chunks...")
        self._vec = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )
        self._matrix = self._vec.fit_transform(self._texts)
        print(f"  [retriever] Index ready. Vocab: {len(self._vec.vocabulary_):,}")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        domain_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Return top_k chunks most similar to query.
        If domain_filter is set (e.g. "HackerRank"), only that domain's
        chunks are considered. Falls back to all domains if no results.
        """
        q_vec = self._vec.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).flatten()

        if domain_filter:
            filtered_scores = scores.copy()
            for i, chunk in enumerate(self.chunks):
                if chunk["domain"].lower() != domain_filter.lower():
                    filtered_scores[i] = 0.0
            top_ids = np.argsort(filtered_scores)[::-1][:top_k]
            results = [
                {**self.chunks[i], "score": float(filtered_scores[i])}
                for i in top_ids
                if filtered_scores[i] > 0.01
            ]
            if results:
                return results
            # Fallback: no domain match → search all
            print(f"  [retriever] No domain-filtered results for '{domain_filter}', falling back to all")

        top_ids = np.argsort(scores)[::-1][:top_k]
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in top_ids
            if scores[i] > 0.005
        ]

    def build_context(
        self,
        query: str,
        top_k: int = 4,
        domain_filter: Optional[str] = None,
        max_chars: int = 3500,
    ) -> tuple[str, list[str], float]:
        """
        Returns (context_string, source_paths, best_score).
        Context is formatted for injection into Claude's system prompt.
        """
        results = self.retrieve(query, top_k=top_k, domain_filter=domain_filter)

        if not results:
            return "", [], 0.0

        best_score = results[0]["score"]
        parts = []
        sources = []
        total = 0

        for r in results:
            snippet = r["text"]
            if total + len(snippet) > max_chars:
                snippet = snippet[: max_chars - total]
            parts.append(
                f"[Source: {r['source']} | Domain: {r['domain']}]\n{snippet}"
            )
            sources.append(r["source"])
            total += len(snippet)
            if total >= max_chars:
                break

        return "\n\n---\n\n".join(parts), sources, best_score