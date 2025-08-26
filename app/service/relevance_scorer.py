# backend/app/service/relevance_scorer.py

import numpy as np

class ArticleRelevanceScorer:
    def __init__(self, alpha=0.9, beta=-0.1):
        self.alpha = alpha
        self.beta = beta

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        a, b = np.array(vec_a), np.array(vec_b)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def compute_score(self, embedding_a, embedding_b, same_category: bool) -> float:
        cos_sim = self.cosine_similarity(embedding_a, embedding_b)
        category_score = 1 if same_category else 0
        score = self.alpha * (1 - cos_sim) + self.beta * category_score
        return score

    def rank_candidates(self, query_embedding, candidates, query_category=None):
        """
        candidates: list of dicts with at least 'embedding', 'category', 'id'
        query_category: optional, for matching
        Returns: sorted list of (id, score) ascending
        """
        results = []
        for c in candidates:
            same_cat = (query_category == c.get('category')) if query_category else False
            score = self.compute_score(query_embedding, c['embedding'], same_cat)
            results.append({'id': c['id'], 'score': score})
        return sorted(results, key=lambda x: x['score'])
