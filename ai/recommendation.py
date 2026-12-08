import math
import datetime
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

from database.db import query_db


class RecommendationEngine:
    """
    Genuine Hybrid Food Recommendation Engine combining:
    1. Content-Based Filtering (TF-IDF over ingredients/description/category/spice + Cosine Similarity)
    2. Collaborative Filtering (User-Item matrix with TruncatedSVD + Item-Item Cosine & Co-occurrence)
    3. Popularity & Bayesian-smoothed Rating fallback for new-user cold-start
    4. Context-Aware Meal-Period boosting, Dietary restrictions, Budget & Stock constraints
    5. Offline Ranking Evaluation (Precision@K, Recall@K, NDCG@K)
    """

    def __init__(self):
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._food_ids_index: List[int] = []

    def get_time_context(self, dt: Optional[datetime.datetime] = None) -> str:
        hour = (dt or datetime.datetime.now()).hour
        if 6 <= hour < 11:
            return "breakfast"
        elif 11 <= hour < 15:
            return "lunch"
        elif 15 <= hour < 19:
            return "evening_snack"
        return "dinner"

    def _build_content_matrix(self, foods: List[Dict[str, Any]]) -> Tuple[TfidfVectorizer, Any, Dict[int, int]]:
        """Builds TF-IDF vectors from dish metadata, ingredients, category, and spice profile."""
        cats = query_db("SELECT id, name FROM food_categories") or []
        cat_name_map = {int(c["id"]): c["name"] for c in cats}

        corpus = []
        id_to_idx: Dict[int, int] = {}
        for idx, f in enumerate(foods):
            fid = int(f["id"])
            id_to_idx[fid] = idx
            cat_n = cat_name_map.get(int(f["category_id"]), "")
            veg_tag = "vegetarian veg" if f.get("is_veg", 1) == 1 else "nonveg"
            doc = " ".join([
                str(f.get("name") or ""),
                cat_n,
                str(f.get("ingredients") or ""),
                str(f.get("description") or ""),
                str(f.get("spice_level") or ""),
                veg_tag,
            ])
            corpus.append(doc)

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        self._vectorizer = vectorizer
        self._tfidf_matrix = matrix
        self._food_ids_index = [int(f["id"]) for f in foods]
        return vectorizer, matrix, id_to_idx

    def _build_collaborative_scores(
        self,
        user_id: int,
        all_foods: List[Dict[str, Any]],
        exclude_order_ids: Optional[set] = None,
    ) -> Tuple[Dict[int, float], Dict[int, int], bool]:
        """
        Builds a Student x Food interaction matrix from non-cancelled orders,
        computes Item-Item Cosine Similarity + SVD latent factor reconstruction,
        and returns (cf_scores_by_food_id, user_food_counts, is_cold_start).
        """
        rows = query_db("""
            SELECT o.id as order_id, o.student_id, oi.food_id, SUM(oi.quantity) as qty
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY o.id, o.student_id, oi.food_id
        """) or []

        if exclude_order_ids:
            rows = [r for r in rows if int(r["order_id"]) not in exclude_order_ids]

        food_ids = [int(f["id"]) for f in all_foods]
        food_idx_map = {fid: i for i, fid in enumerate(food_ids)}
        user_ids = sorted({int(r["student_id"]) for r in rows} | {int(user_id)})
        user_idx_map = {uid: i for i, uid in enumerate(user_ids)}

        mat = np.zeros((len(user_ids), len(food_ids)), dtype=float)
        user_food_counts: Dict[int, int] = {}

        for r in rows:
            uid = int(r["student_id"])
            fid = int(r["food_id"])
            qty = float(r["qty"] or 1)
            if uid in user_idx_map and fid in food_idx_map:
                mat[user_idx_map[uid], food_idx_map[fid]] += qty
                if uid == int(user_id):
                    user_food_counts[fid] = user_food_counts.get(fid, 0) + int(qty)

        u_idx = user_idx_map[int(user_id)]
        u_vec = mat[u_idx]
        is_cold_start = (np.sum(u_vec) == 0)

        cf_scores: Dict[int, float] = {fid: 0.0 for fid in food_ids}
        if is_cold_start or np.sum(mat) == 0:
            return cf_scores, user_food_counts, True

        # Log-scaled interaction weights to prevent domination by heavy buyers
        mat_log = np.log1p(mat)
        item_sim = cosine_similarity(mat_log.T)
        np.fill_diagonal(item_sim, 0.25)

        u_log = mat_log[u_idx]
        raw_item_cf = u_log @ item_sim

        # Blend with TruncatedSVD latent collaborative reconstruction when matrix rank allows
        if min(mat_log.shape) >= 4:
            n_comp = min(5, min(mat_log.shape) - 1)
            try:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                user_factors = svd.fit_transform(mat_log)
                item_factors = svd.components_
                svd_scores = user_factors[u_idx] @ item_factors
                raw_item_cf = 0.65 * raw_item_cf + 0.35 * np.maximum(0.0, svd_scores)
            except Exception:
                pass

        max_cf = float(np.max(raw_item_cf)) if np.max(raw_item_cf) > 0 else 1.0
        for fid, idx in food_idx_map.items():
            cf_scores[fid] = float(raw_item_cf[idx] / max_cf)

        return cf_scores, user_food_counts, False

    def get_recommendations_for_user(
        self,
        user_id: int,
        limit: int = 6,
        max_budget: Optional[float] = None,
        dietary_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates personalized hybrid recommendations with explicit explanations.
        """
        all_foods = query_db("SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0") or []
        if not all_foods:
            all_foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not all_foods:
            return []

        user_row = query_db("SELECT dietary_pref FROM users WHERE id = %s", (user_id,), one=True)
        dietary_pref = (dietary_override or (user_row["dietary_pref"] if user_row else "all") or "all").lower()

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        cf_scores, user_food_counts, is_cold_start = self._build_collaborative_scores(user_id, all_foods)

        # Build user TF-IDF taste profile from past orders
        content_scores: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
        best_matched_seed: Dict[int, str] = {}
        food_name_by_id = {int(f["id"]): f["name"] for f in all_foods}

        if not is_cold_start and user_food_counts:
            user_profile = np.zeros((1, tfidf_matrix.shape[1]), dtype=float)
            item_sim_matrix = cosine_similarity(tfidf_matrix)
            for fid, cnt in user_food_counts.items():
                if fid in id_to_idx:
                    idx = id_to_idx[fid]
                    user_profile += math.log1p(cnt) * tfidf_matrix[idx].toarray()

            if np.linalg.norm(user_profile) > 0:
                profile_sims = cosine_similarity(user_profile, tfidf_matrix)[0]
                for f in all_foods:
                    fid = int(f["id"])
                    idx = id_to_idx[fid]
                    content_scores[fid] = float(profile_sims[idx])
                    # Find closest previously-ordered dish for clear human explanation
                    best_seed_sim, best_seed_name = -1.0, ""
                    for u_fid in user_food_counts:
                        if u_fid in id_to_idx and u_fid != fid:
                            s = float(item_sim_matrix[idx, id_to_idx[u_fid]])
                            if s > best_seed_sim:
                                best_seed_sim = s
                                best_seed_name = food_name_by_id.get(u_fid, "")
                    if best_seed_name and best_seed_sim >= 0.15:
                        best_matched_seed[fid] = best_seed_name

        max_orders = max((int(f.get("total_orders") or 0) for f in all_foods), default=1) or 1
        time_ctx = self.get_time_context()
        scored_foods: List[Dict[str, Any]] = []

        for food in all_foods:
            fid = int(food["id"])
            price = float(food["price"])
            if dietary_pref == "veg" and int(food.get("is_veg", 1)) == 0:
                continue
            if max_budget is not None and price > float(max_budget):
                continue

            # Normalized component scores in [0, 1]
            pop_norm = math.log1p(int(food.get("total_orders") or 0)) / max(math.log1p(max_orders), 1e-6)
            rating_norm = max(0.0, min(1.0, (float(food.get("rating") or 4.2) - 3.0) / 2.0))
            pop_score = 0.55 * pop_norm + 0.45 * rating_norm

            cid = int(food["category_id"])
            ctx_score = 0.0
            ctx_reason = None
            if time_ctx == "breakfast" and cid in [1, 4]:
                ctx_score = 1.0
                ctx_reason = "Perfect morning breakfast pick"
            elif time_ctx == "lunch" and cid in [3, 6]:
                ctx_score = 1.0
                ctx_reason = "Popular lunchtime meal"
            elif time_ctx == "evening_snack" and cid in [2, 4]:
                ctx_score = 1.0
                ctx_reason = "Trending evening snack bite"
            elif time_ctx == "dinner" and cid in [3, 5, 6]:
                ctx_score = 0.9
                ctx_reason = "Great evening comfort meal"

            c_score = content_scores.get(fid, 0.0)
            cf_score = cf_scores.get(fid, 0.0)
            budget_bonus = 0.15 if price <= 65.0 else 0.0

            if is_cold_start:
                # Cold-start weights favor popularity + meal context + affordability
                final_score = (0.50 * pop_score + 0.40 * ctx_score + budget_bonus) * 10.0
            else:
                # Hybrid Personalized blend
                final_score = (
                    0.32 * c_score +
                    0.33 * cf_score +
                    0.20 * ctx_score +
                    0.15 * pop_score +
                    budget_bonus * 0.5
                ) * 10.0

            reasons: List[str] = []
            if fid in user_food_counts:
                reasons.append(f"Ordered {user_food_counts[fid]}x by you")
            elif fid in best_matched_seed and c_score >= 0.20:
                reasons.append(f"Similar ingredients to {best_matched_seed[fid]} ({int(c_score * 100)}% match)")
            if cf_score >= 0.45 and fid not in user_food_counts:
                reasons.append("Popular among peers with similar taste")
            if ctx_reason:
                reasons.append(ctx_reason)
            if not reasons:
                reasons.append(f"Campus cold-start favorite (⭐ {food.get('rating', 4.5)})" if is_cold_start else "Top rated campus favorite")

            scored_foods.append({
                **food,
                "ai_score": round(float(final_score), 2),
                "ai_reason": reasons[0],
                "ai_reason_details": " • ".join(reasons[:2]),
                "score_breakdown": {
                    "content_tfidf": round(c_score, 3),
                    "collaborative_cf": round(cf_score, 3),
                    "context": round(ctx_score, 3),
                    "popularity": round(pop_score, 3),
                    "cold_start": is_cold_start,
                },
            })

        scored_foods.sort(key=lambda x: x["ai_score"], reverse=True)
        return scored_foods[:limit]

    def get_similar_items(self, food_id: int, limit: int = 4) -> List[Dict[str, Any]]:
        """Returns most similar available dishes using TF-IDF + Cosine Similarity."""
        foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not foods:
            return []
        _, tfidf_matrix, id_to_idx = self._build_content_matrix(foods)
        if food_id not in id_to_idx:
            return []

        idx = id_to_idx[food_id]
        sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix)[0]
        ranked = []
        for f in foods:
            fid = int(f["id"])
            if fid == food_id:
                continue
            sim_val = float(sims[id_to_idx[fid]])
            ranked.append({
                **f,
                "similarity_score": round(sim_val, 3),
                "ai_reason": f"{int(sim_val * 100)}% ingredient & flavor match",
            })
        ranked.sort(key=lambda x: x["similarity_score"], reverse=True)
        return ranked[:limit]

    def get_frequently_bought_together(self, food_id: int, limit: int = 3) -> List[Dict[str, Any]]:
        """Finds items most frequently co-ordered in the same basket with food_id."""
        pairs = query_db("""
            SELECT oi2.food_id, COUNT(*) as co_count, f.name, f.price, f.image_url, f.is_veg, f.rating
            FROM order_items oi1
            JOIN order_items oi2 ON oi1.order_id = oi2.order_id AND oi1.food_id != oi2.food_id
            JOIN food_items f ON oi2.food_id = f.id
            WHERE oi1.food_id = %s AND f.is_available = 1
            GROUP BY oi2.food_id, f.name, f.price, f.image_url, f.is_veg, f.rating
            ORDER BY co_count DESC
            LIMIT %s
        """, (food_id, limit)) or []

        for p in pairs:
            p["ai_reason"] = f"Frequently paired together ({p['co_count']} baskets)"
        return pairs

    def get_trending_items(self, limit: int = 6) -> List[Dict[str, Any]]:
        foods = query_db("""
            SELECT * FROM food_items
            WHERE is_available = 1
            ORDER BY total_orders DESC, rating DESC
            LIMIT %s
        """, (limit,)) or []

        for f in foods:
            f["ai_reason"] = f"⭐ {f['rating']} rating from {f['total_orders']} orders"
        return foods

    def evaluate_offline(self, k: int = 5) -> Dict[str, Any]:
        """
        Evaluates Recommendation quality via leave-last-order-out protocol across active users:
        Compares Baseline (global popularity) vs Hybrid (TF-IDF + Collaborative Filtering)
        using Precision@K, Recall@K, and NDCG@K.
        """
        all_foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not all_foods:
            return {"status": "skipped", "reason": "No foods"}

        orders = query_db("""
            SELECT o.id as order_id, o.student_id, o.created_at
            FROM orders o
            WHERE o.order_status != 'CANCELLED'
            ORDER BY o.student_id ASC, o.created_at ASC
        """) or []

        user_orders: Dict[int, List[int]] = {}
        for o in orders:
            user_orders.setdefault(int(o["student_id"]), []).append(int(o["order_id"]))

        eval_users = {uid: oids for uid, oids in user_orders.items() if len(oids) >= 2}
        if not eval_users:
            return {
                "status": "insufficient_history",
                "k": k,
                "evaluated_users": 0,
                "note": "Need >=2 orders per user to run leave-last-order-out ranking evaluation.",
            }

        order_items_map: Dict[int, set] = {}
        all_oi = query_db("SELECT order_id, food_id FROM order_items") or []
        for row in all_oi:
            order_items_map.setdefault(int(row["order_id"]), set()).add(int(row["food_id"]))

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        item_sim = cosine_similarity(tfidf_matrix)

        # Baseline popularity ranking
        pop_ranked = [int(f["id"]) for f in sorted(all_foods, key=lambda x: int(x.get("total_orders") or 0), reverse=True)][:k]

        def _metrics_for_rec(rec_ids: List[int], rel_set: set) -> Tuple[float, float, float]:
            if not rel_set:
                return 0.0, 0.0, 0.0
            hits = [1 if fid in rel_set else 0 for fid in rec_ids[:k]]
            prec = sum(hits) / float(k)
            rec = sum(hits) / float(len(rel_set))
            dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
            idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            return prec, rec, ndcg

        base_p, base_r, base_n = [], [], []
        hyb_p, hyb_r, hyb_n = [], [], []

        for uid, oids in eval_users.items():
            holdout_oid = oids[-1]
            relevant = order_items_map.get(holdout_oid, set())
            if not relevant:
                continue

            # Train collaborative signal excluding the holdout order
            cf_scores, u_counts, _ = self._build_collaborative_scores(uid, all_foods, exclude_order_ids={holdout_oid})
            c_scores = {int(f["id"]): 0.0 for f in all_foods}
            if u_counts:
                profile = np.zeros((1, tfidf_matrix.shape[1]), dtype=float)
                for fid, cnt in u_counts.items():
                    if fid in id_to_idx:
                        profile += math.log1p(cnt) * tfidf_matrix[id_to_idx[fid]].toarray()
                if np.linalg.norm(profile) > 0:
                    sims = cosine_similarity(profile, tfidf_matrix)[0]
                    for f in all_foods:
                        c_scores[int(f["id"])] = float(sims[id_to_idx[int(f["id"])]])

            max_ord = max((int(f.get("total_orders") or 0) for f in all_foods), default=1) or 1
            scored = []
            for f in all_foods:
                fid = int(f["id"])
                pop_n = math.log1p(int(f.get("total_orders") or 0)) / max(math.log1p(max_ord), 1e-6)
                hyb_score = 0.35 * c_scores.get(fid, 0.0) + 0.45 * cf_scores.get(fid, 0.0) + 0.20 * pop_n
                scored.append((fid, hyb_score))
            scored.sort(key=lambda x: x[1], reverse=True)
            hyb_ids = [x[0] for x in scored[:k]]

            bp, br, bn = _metrics_for_rec(pop_ranked, relevant)
            hp, hr, hn = _metrics_for_rec(hyb_ids, relevant)
            base_p.append(bp); base_r.append(br); base_n.append(bn)
            hyb_p.append(hp); hyb_r.append(hr); hyb_n.append(hn)

        if not hyb_p:
            return {"status": "insufficient_history", "k": k, "evaluated_users": 0}

        return {
            "status": "evaluated",
            "protocol": "leave_last_order_out",
            "k": k,
            "evaluated_users": len(hyb_p),
            "baseline": {
                "algorithm": "Popularity Baseline",
                f"precision_at_{k}": round(float(np.mean(base_p)), 4),
                f"recall_at_{k}": round(float(np.mean(base_r)), 4),
                f"ndcg_at_{k}": round(float(np.mean(base_n)), 4),
            },
            "improved": {
                "algorithm": "Hybrid TF-IDF + SVD Collaborative Filtering",
                f"precision_at_{k}": round(float(np.mean(hyb_p)), 4),
                f"recall_at_{k}": round(float(np.mean(hyb_r)), 4),
                f"ndcg_at_{k}": round(float(np.mean(hyb_n)), 4),
            },
        }


# Singleton instance
recommendation_engine = RecommendationEngine()
