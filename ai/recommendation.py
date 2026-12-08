import math
import datetime
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

from database.db import query_db, execute_db


class RecommendationEngine:
    """
    MealPe 2.0 Genuine Hybrid Food Recommendation Engine:
    1. Content-Based Filtering (TF-IDF over name/category/ingredients/description/spice + Cosine)
    2. Collaborative Filtering (Implicit + Explicit interaction matrix: orders + cart_add + clicks via TruncatedSVD)
    3. Popularity Bias Mitigation (log + inverse-item-frequency weighting)
    4. Maximal Marginal Relevance (MMR) Diversity Re-ranking across categories & flavor profiles
    5. Offline Evaluation: Precision@K, Recall@K, NDCG@K, Catalog Coverage & Intra-List Diversity
    """

    EVENT_WEIGHTS = {"impression": 0.05, "click": 0.35, "cart_add": 0.65, "order": 1.0}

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

    def record_interaction(
        self,
        student_id: int,
        food_id: int,
        event_type: str = "click",
        position: int = 0,
    ) -> None:
        """Logs genuine student recommendation interactions for continuous learning."""
        if not student_id or not food_id:
            return
        clean_evt = event_type if event_type in self.EVENT_WEIGHTS else "click"
        try:
            execute_db("""
                INSERT INTO recommendation_interactions
                (student_id, food_id, event_type, context_slot, position, created_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
            """, (int(student_id), int(food_id), clean_evt, self.get_time_context(), int(position)))
        except Exception:
            pass

    def _build_content_matrix(self, foods: List[Dict[str, Any]]) -> Tuple[TfidfVectorizer, Any, Dict[int, int]]:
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
        Combines completed order quantities + logged implicit recommendation_interactions
        into a debiased Student x Food matrix scored with Item-Item Cosine + TruncatedSVD.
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

        try:
            int_rows = query_db("""
                SELECT student_id, food_id, event_type
                FROM recommendation_interactions
                WHERE event_type IN ('click', 'cart_add', 'order')
            """) or []
        except Exception:
            int_rows = []

        food_ids = [int(f["id"]) for f in all_foods]
        food_idx_map = {fid: i for i, fid in enumerate(food_ids)}
        all_uids = {int(r["student_id"]) for r in rows} | {int(r["student_id"]) for r in int_rows} | {int(user_id)}
        user_ids = sorted(all_uids)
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

        for ir in int_rows:
            uid = int(ir["student_id"])
            fid = int(ir["food_id"])
            w = self.EVENT_WEIGHTS.get(ir.get("event_type", "click"), 0.25)
            if uid in user_idx_map and fid in food_idx_map:
                mat[user_idx_map[uid], food_idx_map[fid]] += w

        u_idx = user_idx_map[int(user_id)]
        u_vec = mat[u_idx]
        is_cold_start = (np.sum(u_vec) == 0)

        cf_scores: Dict[int, float] = {fid: 0.0 for fid in food_ids}
        if is_cold_start or np.sum(mat) == 0:
            return cf_scores, user_food_counts, True

        # Inverse-item-frequency dampening reduces blockbuster popularity bias
        mat_log = np.log1p(mat)
        item_user_support = np.sum(mat_log > 0, axis=0)
        idf_weights = 1.0 / np.log1p(1.0 + item_user_support)
        mat_debiased = mat_log * idf_weights

        item_sim = cosine_similarity(mat_debiased.T)
        np.fill_diagonal(item_sim, 0.20)

        u_log = mat_debiased[u_idx]
        raw_item_cf = u_log @ item_sim

        if min(mat_debiased.shape) >= 4:
            n_comp = min(5, min(mat_debiased.shape) - 1)
            try:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                user_factors = svd.fit_transform(mat_debiased)
                item_factors = svd.components_
                svd_scores = user_factors[u_idx] @ item_factors
                raw_item_cf = 0.60 * raw_item_cf + 0.40 * np.maximum(0.0, svd_scores)
            except Exception:
                pass

        max_cf = float(np.max(raw_item_cf)) if np.max(raw_item_cf) > 0 else 1.0
        for fid, idx in food_idx_map.items():
            cf_scores[fid] = float(raw_item_cf[idx] / max_cf)

        return cf_scores, user_food_counts, False

    @staticmethod
    def _mmr_rerank(
        candidates: List[Dict[str, Any]],
        id_to_idx: Dict[int, int],
        sim_matrix: np.ndarray,
        limit: int,
        lambda_div: float = 0.74,
    ) -> List[Dict[str, Any]]:
        """
        Maximal Marginal Relevance re-ranking balancing personalized relevance
        against ingredient & category diversity.
        """
        if len(candidates) <= 1 or limit <= 1:
            return candidates[:limit]

        max_rel = max((c["ai_score"] for c in candidates), default=1.0) or 1.0
        selected: List[Dict[str, Any]] = []
        remaining = list(candidates)

        while remaining and len(selected) < limit:
            best_item = None
            best_mmr = -1e9
            for cand in remaining:
                rel = cand["ai_score"] / max_rel
                if not selected:
                    mmr = rel
                else:
                    c_idx = id_to_idx.get(int(cand["id"]))
                    max_sim = 0.0
                    for sel in selected:
                        s_idx = id_to_idx.get(int(sel["id"]))
                        cos_s = float(sim_matrix[c_idx, s_idx]) if (c_idx is not None and s_idx is not None) else 0.0
                        cat_pen = 0.25 if int(cand["category_id"]) == int(sel["category_id"]) else 0.0
                        max_sim = max(max_sim, min(1.0, cos_s + cat_pen))
                    mmr = lambda_div * rel - (1.0 - lambda_div) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_item = cand
            if best_item is None:
                break
            selected.append(best_item)
            remaining.remove(best_item)
        return selected

    def get_recommendations_for_user(
        self,
        user_id: int,
        limit: int = 6,
        max_budget: Optional[float] = None,
        dietary_override: Optional[str] = None,
        apply_diversity: bool = True,
    ) -> List[Dict[str, Any]]:
        all_foods = query_db("SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0") or []
        if not all_foods:
            all_foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not all_foods:
            return []

        user_row = query_db("SELECT dietary_pref FROM users WHERE id = %s", (user_id,), one=True)
        dietary_pref = (dietary_override or (user_row["dietary_pref"] if user_row else "all") or "all").lower()

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        item_sim_matrix = cosine_similarity(tfidf_matrix)
        cf_scores, user_food_counts, is_cold_start = self._build_collaborative_scores(user_id, all_foods)

        content_scores: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
        best_matched_seed: Dict[int, str] = {}
        food_name_by_id = {int(f["id"]): f["name"] for f in all_foods}

        if not is_cold_start and user_food_counts:
            user_profile = np.zeros((1, tfidf_matrix.shape[1]), dtype=float)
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

            # Debiased popularity (square-root dampening prevents blockbuster lock-in)
            raw_pop = math.log1p(int(food.get("total_orders") or 0)) / max(math.log1p(max_orders), 1e-6)
            pop_norm = math.sqrt(max(0.0, raw_pop)) * 0.85
            rating_norm = max(0.0, min(1.0, (float(food.get("rating") or 4.2) - 3.0) / 2.0))
            pop_score = 0.45 * pop_norm + 0.55 * rating_norm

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
            budget_bonus = 0.12 if price <= 65.0 else 0.0

            if is_cold_start:
                final_score = (0.45 * pop_score + 0.43 * ctx_score + budget_bonus) * 10.0
            else:
                final_score = (
                    0.32 * c_score
                    + 0.36 * cf_score
                    + 0.20 * ctx_score
                    + 0.12 * pop_score
                    + budget_bonus * 0.5
                ) * 10.0

            reasons: List[str] = []
            if fid in user_food_counts:
                reasons.append(f"Ordered {user_food_counts[fid]}x by you")
            elif fid in best_matched_seed and c_score >= 0.18:
                reasons.append(f"Similar ingredients to {best_matched_seed[fid]} ({int(c_score * 100)}% match)")
            if cf_score >= 0.40 and fid not in user_food_counts:
                reasons.append("Popular among peers with similar taste")
            if ctx_reason:
                reasons.append(ctx_reason)
            if not reasons:
                reasons.append(f"Diverse cold-start pick (⭐ {food.get('rating', 4.5)})" if is_cold_start else "Top rated campus favorite")

            scored_foods.append({
                **food,
                "ai_score": round(float(final_score), 2),
                "ai_reason": reasons[0],
                "ai_reason_details": " • ".join(reasons[:2]),
                "score_breakdown": {
                    "content_tfidf": round(c_score, 3),
                    "collaborative_cf": round(cf_score, 3),
                    "context": round(ctx_score, 3),
                    "popularity_debiased": round(pop_score, 3),
                    "cold_start": is_cold_start,
                },
            })

        scored_foods.sort(key=lambda x: x["ai_score"], reverse=True)
        if apply_diversity:
            return self._mmr_rerank(scored_foods, id_to_idx, item_sim_matrix, limit=limit)
        return scored_foods[:limit]

    def get_similar_items(self, food_id: int, limit: int = 4) -> List[Dict[str, Any]]:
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
        Evaluates recommendation ranking quality via leave-last-order-out protocol:
        Precision@K, Recall@K, NDCG@K, Catalog Coverage@K, and Intra-List Diversity@K.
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
                "note": "Need >=2 orders per user for leave-last-order-out evaluation.",
            }

        order_items_map: Dict[int, set] = {}
        for row in (query_db("SELECT order_id, food_id FROM order_items") or []):
            order_items_map.setdefault(int(row["order_id"]), set()).add(int(row["food_id"]))

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        item_sim = cosine_similarity(tfidf_matrix)

        pop_ranked = [
            int(f["id"])
            for f in sorted(all_foods, key=lambda x: int(x.get("total_orders") or 0), reverse=True)
        ][:k]

        def _metrics_for_rec(rec_ids: List[int], rel_set: set) -> Tuple[float, float, float, float]:
            if not rel_set:
                return 0.0, 0.0, 0.0, 0.0
            hits = [1 if fid in rel_set else 0 for fid in rec_ids[:k]]
            prec = sum(hits) / float(k)
            rec = sum(hits) / float(len(rel_set))
            dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
            idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            # Intra-List Diversity: 1 - average pairwise cosine similarity inside rec_ids
            pair_sims = []
            for i in range(len(rec_ids)):
                for j in range(i + 1, len(rec_ids)):
                    idx_i, idx_j = id_to_idx.get(rec_ids[i]), id_to_idx.get(rec_ids[j])
                    if idx_i is not None and idx_j is not None:
                        pair_sims.append(float(item_sim[idx_i, idx_j]))
            ild = (1.0 - float(np.mean(pair_sims))) if pair_sims else 0.0
            return prec, rec, ndcg, ild

        base_p, base_r, base_n, base_d = [], [], [], []
        hyb_p, hyb_r, hyb_n, hyb_d = [], [], [], []
        base_covered, hyb_covered = set(), set()

        for uid, oids in eval_users.items():
            holdout_oid = oids[-1]
            relevant = order_items_map.get(holdout_oid, set())
            if not relevant:
                continue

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
            scored_cands = []
            for f in all_foods:
                fid = int(f["id"])
                pop_n = math.sqrt(math.log1p(int(f.get("total_orders") or 0)) / max(math.log1p(max_ord), 1e-6))
                hyb_score = (0.35 * c_scores.get(fid, 0.0) + 0.50 * cf_scores.get(fid, 0.0) + 0.15 * pop_n) * 10.0
                scored_cands.append({**f, "ai_score": hyb_score})
            scored_cands.sort(key=lambda x: x["ai_score"], reverse=True)
            mmr_selected = self._mmr_rerank(scored_cands, id_to_idx, item_sim, limit=k, lambda_div=0.78)
            hyb_ids = [int(x["id"]) for x in mmr_selected]

            base_covered.update(pop_ranked)
            hyb_covered.update(hyb_ids)
            bp, br, bn, bd = _metrics_for_rec(pop_ranked, relevant)
            hp, hr, hn, hd = _metrics_for_rec(hyb_ids, relevant)
            base_p.append(bp); base_r.append(br); base_n.append(bn); base_d.append(bd)
            hyb_p.append(hp); hyb_r.append(hr); hyb_n.append(hn); hyb_d.append(hd)

        if not hyb_p:
            return {"status": "insufficient_history", "k": k, "evaluated_users": 0}

        n_catalog = max(1, len(all_foods))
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
                f"coverage_at_{k}": round(len(base_covered) / n_catalog, 4),
                f"diversity_at_{k}": round(float(np.mean(base_d)), 4),
            },
            "improved": {
                "algorithm": "Debiased Hybrid TF-IDF + SVD CF + MMR",
                f"precision_at_{k}": round(float(np.mean(hyb_p)), 4),
                f"recall_at_{k}": round(float(np.mean(hyb_r)), 4),
                f"ndcg_at_{k}": round(float(np.mean(hyb_n)), 4),
                f"coverage_at_{k}": round(len(hyb_covered) / n_catalog, 4),
                f"diversity_at_{k}": round(float(np.mean(hyb_d)), 4),
            },
        }


recommendation_engine = RecommendationEngine()
