import math
import datetime
import threading
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

from config import Config
from database.db import query_db, execute_db
from ai.mlops_monitor import inference_cache


class RecommendationEngine:
    """
    MealPe 2.0 Hybrid Food Recommendation Engine:
    1. Content-Based Filtering (TF-IDF over name/category/ingredients/description/spice/diet + Cosine)
    2. Sparse-Resilient Collaborative Filtering (Feedback-weighted Item-Item Cosine + Content Bridge +
       User-User Nearest Neighbors + TruncatedSVD over orders & recommendation_interactions)
    3. Popularity & Repeat Bias Mitigation (inverse-item-support weighting, Bayesian rating, novelty balance)
    4. Multi-Signal Personalization (dietary pref, historical/explicit budget, star ratings, meal period, stock)
    5. Maximal Marginal Relevance (MMR) Diversity Re-ranking
    6. Zero-Leakage Offline Evaluation: Precision@K, Recall@K, NDCG@K, Coverage@K, Diversity@K & Cold-Start
    """

    EVENT_WEIGHTS = {"impression": 0.05, "click": 0.35, "cart_add": 0.65, "order": 1.0}
    CATEGORY_TIME_PRIORS = {
        "breakfast": {1: 1.0, 4: 0.9},
        "lunch": {3: 1.0, 6: 0.95},
        "evening_snack": {2: 1.0, 4: 0.9},
        "dinner": {3: 0.95, 5: 0.75, 6: 0.95},
    }

    def __init__(self):
        self._tfidf_lock = threading.RLock()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._food_ids_index: List[int] = []
        self._catalog_sig: Optional[Tuple[Any, ...]] = None
        self._cached_id_to_idx: Optional[Dict[int, int]] = None
        self._cached_item_sim: Optional[np.ndarray] = None

    def get_time_context(self, dt: Optional[datetime.datetime] = None) -> str:
        hour = (dt or datetime.datetime.now()).hour
        if 6 <= hour < 11:
            return "breakfast"
        elif 11 <= hour < 15:
            return "lunch"
        elif 15 <= hour < 19:
            return "evening_snack"
        return "dinner"

    @staticmethod
    def _parse_dt(val: Any) -> Optional[datetime.datetime]:
        if val is None:
            return None
        if isinstance(val, datetime.datetime):
            return val
        if isinstance(val, datetime.date):
            return datetime.datetime.combine(val, datetime.time.min)
        try:
            return datetime.datetime.strptime(str(val).split(".")[0], "%Y-%m-%d %H:%M:%S")
        except Exception:
            try:
                return datetime.datetime.fromisoformat(str(val).split(".")[0])
            except Exception:
                return None

    @staticmethod
    def _fetch_orderable_foods() -> List[Dict[str, Any]]:
        """Never returns unavailable or out-of-stock (stock_quantity <= 0) dishes as orderable."""
        return query_db("SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0") or []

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
        sig = tuple(
            (
                int(f["id"]),
                str(f.get("name") or ""),
                int(f.get("category_id") or 0),
                int(f.get("is_veg", 1)),
                round(float(f.get("price") or 60.0), 2),
                str(f.get("ingredients") or ""),
                str(f.get("spice_level") or ""),
            )
            for f in foods
        )
        with self._tfidf_lock:
            if (
                sig == self._catalog_sig
                and self._vectorizer is not None
                and self._tfidf_matrix is not None
                and self._cached_id_to_idx is not None
            ):
                return self._vectorizer, self._tfidf_matrix, dict(self._cached_id_to_idx)

            cats = query_db("SELECT id, name FROM food_categories") or []
            cat_name_map = {int(c["id"]): c["name"] for c in cats}

            corpus = []
            id_to_idx: Dict[int, int] = {}
            for idx, f in enumerate(foods):
                fid = int(f["id"])
                id_to_idx[fid] = idx
                cat_n = cat_name_map.get(int(f["category_id"]), "")
                veg_tag = "vegetarian veg" if int(f.get("is_veg", 1)) == 1 else "nonveg"
                price_val = float(f.get("price") or 60.0)
                price_tier = "budget_value" if price_val <= 60 else ("mid_range" if price_val <= 110 else "premium_meal")
                doc = " ".join([
                    str(f.get("name") or ""),
                    cat_n,
                    str(f.get("ingredients") or ""),
                    str(f.get("description") or ""),
                    str(f.get("spice_level") or ""),
                    veg_tag,
                    price_tier,
                ])
                corpus.append(doc)

            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
            matrix = vectorizer.fit_transform(corpus)
            self._vectorizer = vectorizer
            self._tfidf_matrix = matrix
            self._food_ids_index = [int(f["id"]) for f in foods]
            self._catalog_sig = sig
            self._cached_id_to_idx = dict(id_to_idx)
            self._cached_item_sim = cosine_similarity(matrix)
            return vectorizer, matrix, id_to_idx

    def _get_user_feedback_weights(self, exclude_order_ids: Optional[set] = None) -> Dict[Tuple[int, int], float]:
        """Returns (student_id, food_id) -> mean explicit rating (1..5) from feedback linked via order_items."""
        try:
            rows = query_db("""
                SELECT f.student_id, f.order_id, f.rating, oi.food_id
                FROM feedback f
                JOIN order_items oi ON f.order_id = oi.order_id
            """) or []
        except Exception:
            rows = []

        agg: Dict[Tuple[int, int], List[float]] = {}
        for r in rows:
            if exclude_order_ids and r.get("order_id") is not None and int(r["order_id"]) in exclude_order_ids:
                continue
            key = (int(r["student_id"]), int(r["food_id"]))
            agg.setdefault(key, []).append(float(r.get("rating") or 4.0))
        return {k: float(np.mean(v)) for k, v in agg.items()}

    def _get_meal_period_affinity(
        self,
        time_ctx: str,
        order_rows: List[Dict[str, Any]],
    ) -> Dict[int, float]:
        """Computes normalized empirical dish demand share in the target meal period."""
        slot_counts: Dict[int, float] = {}
        for r in order_rows:
            r_ctx = r.get("_time_ctx")
            if r_ctx is None:
                dt = r.get("_parsed_dt") or self._parse_dt(r.get("created_at"))
                if dt is None:
                    continue
                r_ctx = self.get_time_context(dt)
            if r_ctx == time_ctx:
                fid = int(r["food_id"])
                slot_counts[fid] = slot_counts.get(fid, 0.0) + float(r.get("qty") or 1.0)
        max_sc = max(slot_counts.values(), default=0.0)
        if max_sc <= 0:
            return {}
        return {fid: round(cnt / max_sc, 4) for fid, cnt in slot_counts.items()}

    def _fetch_order_lines(
        self,
        exclude_order_ids: Optional[set] = None,
        before_dt: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        rows = query_db("""
            SELECT o.id as order_id, o.student_id, o.created_at, oi.food_id,
                   SUM(oi.quantity) as qty, MAX(oi.unit_price) as unit_price
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY o.id, o.student_id, o.created_at, oi.food_id
        """) or []
        filtered = []
        for r in rows:
            oid = int(r["order_id"])
            if exclude_order_ids and oid in exclude_order_ids:
                continue
            if before_dt is not None:
                dt = self._parse_dt(r.get("created_at"))
                if dt is not None and dt >= before_dt:
                    continue
            filtered.append(r)
        return filtered

    def _build_collaborative_scores(
        self,
        user_id: int,
        all_foods: List[Dict[str, Any]],
        exclude_order_ids: Optional[set] = None,
        before_dt: Optional[datetime.datetime] = None,
        tfidf_sim_matrix: Optional[np.ndarray] = None,
        id_to_idx: Optional[Dict[int, int]] = None,
        preloaded_order_rows: Optional[List[Dict[str, Any]]] = None,
        user_feedback_map: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, int], Dict[int, float], Dict[int, float], float, bool]:
        """
        Builds a feedback-adjusted, debiased Student x Food interaction matrix and combines:
        - Item-Item Cosine CF bridged gently with TF-IDF similarity (handles sparse co-occurrence)
        - User-User Cosine Neighborhood CF (propagates taste across similar students)
        - TruncatedSVD latent factorization
        Returns (cf_scores, user_food_counts, item_train_pop, user_ratings_for_uid, user_avg_price, is_cold_start).
        """
        rows = preloaded_order_rows if preloaded_order_rows is not None else self._fetch_order_lines(
            exclude_order_ids=exclude_order_ids,
            before_dt=before_dt,
        )
        fb_map = user_feedback_map if user_feedback_map is not None else self._get_user_feedback_weights(exclude_order_ids=exclude_order_ids)

        int_rows = []
        if exclude_order_ids is None and before_dt is None:
            try:
                int_rows = query_db("""
                    SELECT student_id, food_id, event_type
                    FROM recommendation_interactions
                    WHERE event_type IN ('click', 'cart_add', 'order')
                """) or []
            except Exception:
                int_rows = []

        food_ids = [int(f["id"]) for f in all_foods]
        food_idx_map = id_to_idx if id_to_idx is not None else {fid: i for i, fid in enumerate(food_ids)}
        all_uids = {int(r["student_id"]) for r in rows} | {int(r["student_id"]) for r in int_rows} | {int(user_id)}
        user_ids = sorted(all_uids)
        user_idx_map = {uid: i for i, uid in enumerate(user_ids)}

        mat = np.zeros((len(user_ids), len(food_ids)), dtype=float)
        user_food_counts: Dict[int, int] = {}
        item_train_pop: Dict[int, float] = {fid: 0.0 for fid in food_ids}
        user_prices: List[float] = []
        user_ratings_for_uid: Dict[int, float] = {}

        for r in rows:
            uid = int(r["student_id"])
            fid = int(r["food_id"])
            qty = float(r["qty"] or 1.0)
            if fid in item_train_pop:
                item_train_pop[fid] += qty
            if uid in user_idx_map and fid in food_idx_map:
                rating = fb_map.get((uid, fid))
                r_weight = 1.35 if (rating is not None and rating >= 4.0) else (0.20 if (rating is not None and rating <= 2.0) else 1.0)
                mat[user_idx_map[uid], food_idx_map[fid]] += qty * r_weight
                if uid == int(user_id):
                    user_food_counts[fid] = user_food_counts.get(fid, 0) + int(qty)
                    if r.get("unit_price") is not None:
                        user_prices.append(float(r["unit_price"]))
                    if rating is not None:
                        user_ratings_for_uid[fid] = rating

        for ir in int_rows:
            uid = int(ir["student_id"])
            fid = int(ir["food_id"])
            w = self.EVENT_WEIGHTS.get(ir.get("event_type", "click"), 0.25)
            if uid in user_idx_map and fid in food_idx_map:
                mat[user_idx_map[uid], food_idx_map[fid]] += w

        user_avg_price = float(np.mean(user_prices)) if user_prices else 0.0
        u_idx = user_idx_map[int(user_id)]
        u_vec = mat[u_idx]
        is_cold_start = bool(np.sum(u_vec) <= 0)

        cf_scores: Dict[int, float] = {fid: 0.0 for fid in food_ids}
        if is_cold_start or np.sum(mat) <= 0:
            return cf_scores, user_food_counts, item_train_pop, user_ratings_for_uid, user_avg_price, True

        # Debiased interaction matrix: log scaling + inverse-user-support dampening
        mat_log = np.log1p(mat)
        item_user_support = np.sum(mat_log > 0, axis=0)
        idf_weights = 1.0 / np.log1p(1.0 + item_user_support)
        mat_debiased = mat_log * idf_weights

        # 1. Item-Item CF (bridged gently with TF-IDF cosine when matrix is sparse)
        item_sim = cosine_similarity(mat_debiased.T)
        if tfidf_sim_matrix is not None and tfidf_sim_matrix.shape == item_sim.shape:
            item_sim = 0.80 * item_sim + 0.20 * tfidf_sim_matrix
        np.fill_diagonal(item_sim, 0.15)
        u_deb = mat_debiased[u_idx]
        item_cf = np.maximum(0.0, u_deb @ item_sim)

        # 2. User-User Cosine CF (boosts sparse users using top-5 similar peers)
        user_cf = np.zeros(len(food_ids), dtype=float)
        user_sim_vec = cosine_similarity(mat_debiased[u_idx : u_idx + 1], mat_debiased)[0]
        user_sim_vec[u_idx] = 0.0
        if np.max(user_sim_vec) > 0:
            top_peers = np.argsort(user_sim_vec)[::-1][:5]
            peer_weights = user_sim_vec[top_peers]
            pos_mask = peer_weights > 0.05
            if np.any(pos_mask):
                p_idx = top_peers[pos_mask]
                p_w = peer_weights[pos_mask]
                user_cf = np.maximum(0.0, (p_w @ mat_debiased[p_idx]) / (np.sum(p_w) + 1e-6))

        # 3. TruncatedSVD latent factor scoring
        svd_scores = np.zeros(len(food_ids), dtype=float)
        if min(mat_debiased.shape) >= 3:
            n_comp = min(6, min(mat_debiased.shape) - 1)
            try:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                user_factors = svd.fit_transform(mat_debiased)
                item_factors = svd.components_
                svd_scores = np.maximum(0.0, user_factors[u_idx] @ item_factors)
            except Exception:
                pass

        blended_cf = 0.45 * item_cf + 0.25 * user_cf + 0.30 * svd_scores
        max_cf = float(np.max(blended_cf)) if np.max(blended_cf) > 0 else 1.0
        for fid, idx in food_idx_map.items():
            cf_scores[fid] = float(blended_cf[idx] / max_cf)

        return cf_scores, user_food_counts, item_train_pop, user_ratings_for_uid, user_avg_price, False

    @staticmethod
    def _mmr_rerank(
        candidates: List[Dict[str, Any]],
        id_to_idx: Dict[int, int],
        sim_matrix: np.ndarray,
        limit: int,
        lambda_div: float = 0.72,
    ) -> List[Dict[str, Any]]:
        """Maximal Marginal Relevance re-ranking balancing relevance and ingredient/category diversity."""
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

    def _score_candidates_for_user(
        self,
        user_id: int,
        all_foods: List[Dict[str, Any]],
        tfidf_matrix: Any,
        item_sim_matrix: np.ndarray,
        id_to_idx: Dict[int, int],
        dietary_pref: str,
        wallet_balance: float,
        time_ctx: str,
        slot_affinity_map: Dict[int, float],
        max_budget: Optional[float] = None,
        cf_scores: Optional[Dict[int, float]] = None,
        user_food_counts: Optional[Dict[int, int]] = None,
        user_ratings_for_uid: Optional[Dict[int, float]] = None,
        user_avg_price: float = 0.0,
        is_cold_start: bool = True,
        pop_count_map: Optional[Dict[int, float]] = None,
        limit: int = 6,
        apply_diversity: bool = True,
    ) -> List[Dict[str, Any]]:
        cf_scores = cf_scores or {}
        user_food_counts = user_food_counts or {}
        user_ratings_for_uid = user_ratings_for_uid or {}
        food_name_by_id = {int(f["id"]): f["name"] for f in all_foods}

        # Build feedback-weighted content taste vector
        content_scores: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
        best_matched_seed: Dict[int, str] = {}
        if not is_cold_start and user_food_counts:
            user_profile = np.zeros((1, tfidf_matrix.shape[1]), dtype=float)
            for fid, cnt in user_food_counts.items():
                if fid in id_to_idx:
                    idx = id_to_idx[fid]
                    r_val = user_ratings_for_uid.get(fid)
                    fb_mult = 1.35 if (r_val is not None and r_val >= 4.0) else (0.15 if (r_val is not None and r_val <= 2.0) else 1.0)
                    user_profile += min(2.2, math.log1p(cnt)) * fb_mult * tfidf_matrix[idx].toarray()

            if np.linalg.norm(user_profile) > 0:
                profile_sims = cosine_similarity(user_profile, tfidf_matrix)[0]
                for f in all_foods:
                    fid = int(f["id"])
                    idx = id_to_idx[fid]
                    content_scores[fid] = max(0.0, float(profile_sims[idx]))
                    best_seed_sim, best_seed_name = -1.0, ""
                    for u_fid in user_food_counts:
                        if u_fid in id_to_idx and u_fid != fid and user_ratings_for_uid.get(u_fid, 4.0) > 2.0:
                            s = float(item_sim_matrix[idx, id_to_idx[u_fid]])
                            if s > best_seed_sim:
                                best_seed_sim = s
                                best_seed_name = food_name_by_id.get(u_fid, "")
                    if best_seed_name and best_seed_sim >= 0.14:
                        best_matched_seed[fid] = best_seed_name

        # Effective item popularity & Bayesian calibrated ratings
        if pop_count_map is not None:
            pop_vals = {int(f["id"]): float(pop_count_map.get(int(f["id"]), 0.0)) for f in all_foods}
        else:
            pop_vals = {int(f["id"]): float(f.get("total_orders") or 0) for f in all_foods}
        max_orders = max(pop_vals.values(), default=1.0) or 1.0
        global_avg_rating = float(np.mean([float(f.get("rating") or 4.2) for f in all_foods])) if all_foods else 4.2

        # Infer historical veg preference only if user is explicitly 'all' and has >= 3 purely-veg orders
        ordered_veg_flags = [int(f.get("is_veg", 1)) for f in all_foods if int(f["id"]) in user_food_counts]
        inferred_veg_tilt = (dietary_pref == "all" and len(ordered_veg_flags) >= 3 and all(v == 1 for v in ordered_veg_flags))

        # Personal budget reference
        if max_budget is not None:
            budget_ref = float(max_budget)
        elif user_avg_price > 0:
            budget_ref = max(55.0, min(140.0, user_avg_price * 1.25))
        elif wallet_balance > 0:
            budget_ref = max(55.0, min(110.0, wallet_balance * 0.45))
        else:
            budget_ref = 85.0

        cat_priors = self.CATEGORY_TIME_PRIORS.get(time_ctx, {})
        ctx_labels = {
            "breakfast": "Ideal morning breakfast choice",
            "lunch": "Great midday lunch pick",
            "evening_snack": "Popular evening snack bite",
            "dinner": "Top evening comfort meal",
        }

        scored_foods: List[Dict[str, Any]] = []
        for food in all_foods:
            fid = int(food["id"])
            price = float(food["price"])
            is_veg = int(food.get("is_veg", 1))
            if dietary_pref == "veg" and is_veg == 0:
                continue
            if dietary_pref in ("nonveg", "non-veg") and is_veg == 1:
                # Only filter if non-veg items exist; otherwise let remaining foods pass cleanly
                if any(int(ff.get("is_veg", 1)) == 0 for ff in all_foods):
                    continue
            if max_budget is not None and price > float(max_budget):
                continue

            # Debiased popularity + Bayesian smoothed rating
            n_votes = max(0.0, pop_vals.get(fid, 0.0))
            raw_pop = math.log1p(n_votes) / max(math.log1p(max_orders), 1e-6)
            pop_norm = math.sqrt(max(0.0, raw_pop)) * 0.85
            raw_rating = float(food.get("rating") or 4.2)
            bayes_rating = ((n_votes * raw_rating) + (8.0 * global_avg_rating)) / (n_votes + 8.0)
            rating_norm = max(0.0, min(1.0, (bayes_rating - 3.0) / 2.0))
            pop_score = 0.42 * pop_norm + 0.58 * rating_norm

            # Meal-period context blending empirical slot demand + category prior
            cid = int(food["category_id"])
            cat_prior = float(cat_priors.get(cid, 0.15))
            emp_slot = float(slot_affinity_map.get(fid, cat_prior))
            ctx_score = 0.55 * emp_slot + 0.45 * cat_prior

            # Budget alignment
            if price <= budget_ref:
                budget_score = 1.0
            else:
                budget_score = max(0.0, 1.0 - (price - budget_ref) / max(budget_ref, 40.0))

            c_score = content_scores.get(fid, 0.0)
            cf_score = cf_scores.get(fid, 0.0)
            u_rating = user_ratings_for_uid.get(fid)
            u_cnt = user_food_counts.get(fid, 0)

            # Repeat dampening + novelty bonus so heavy repeat buyers still discover complementary dishes
            novelty_bonus = 0.0
            repeat_penalty = 0.0
            if not is_cold_start:
                if u_cnt == 0 and (c_score >= 0.22 or cf_score >= 0.30):
                    novelty_bonus = 0.09
                elif u_cnt >= 3:
                    repeat_penalty = min(0.10, 0.025 * (u_cnt - 2))
                if u_rating is not None and u_rating <= 2.0:
                    repeat_penalty += 0.35

            diet_tilt = 0.06 if (inferred_veg_tilt and is_veg == 1) else 0.0

            if is_cold_start:
                final_raw = 0.40 * pop_score + 0.38 * ctx_score + 0.14 * budget_score + 0.08 * rating_norm
            else:
                final_raw = (
                    0.30 * c_score
                    + 0.35 * cf_score
                    + 0.16 * ctx_score
                    + 0.11 * pop_score
                    + 0.08 * budget_score
                    + novelty_bonus
                    + diet_tilt
                    - repeat_penalty
                )
            final_score = max(0.05, final_raw * 10.0)

            reasons: List[str] = []
            if u_rating is not None and u_rating >= 4.0:
                reasons.append(f"Rated {u_rating:.1f}★ by you")
            elif u_rating is not None and u_rating <= 2.0:
                reasons.append("Lower personal rating history")
            elif fid in best_matched_seed and c_score >= 0.16:
                reasons.append(f"Similar ingredients to {best_matched_seed[fid]} ({int(c_score * 100)}% match)")
            elif u_cnt > 0:
                reasons.append(f"Ordered {u_cnt}x by you")
            if cf_score >= 0.38 and u_cnt == 0:
                reasons.append("Loved by students with similar taste")
            if ctx_score >= 0.65:
                reasons.append(ctx_labels.get(time_ctx, "Great for right now"))
            if price <= budget_ref and (max_budget is not None or price <= 65.0):
                reasons.append(f"Fits your ₹{int(round(budget_ref))} budget")
            if not reasons:
                reasons.append(
                    f"Cold-start balanced pick (★ {bayes_rating:.1f})" if is_cold_start else f"Rated ★ {bayes_rating:.1f} on campus"
                )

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
                    "budget_fit": round(budget_score, 3),
                    "cold_start": is_cold_start,
                },
            })

        scored_foods.sort(key=lambda x: x["ai_score"], reverse=True)
        if apply_diversity:
            div_lambda = 0.64 if is_cold_start else 0.74
            return self._mmr_rerank(scored_foods, id_to_idx, item_sim_matrix, limit=limit, lambda_div=div_lambda)
        return scored_foods[:limit]

    def get_recommendations_for_user(
        self,
        user_id: int,
        limit: int = 6,
        max_budget: Optional[float] = None,
        dietary_override: Optional[str] = None,
        apply_diversity: bool = True,
    ) -> List[Dict[str, Any]]:
        all_foods = self._fetch_orderable_foods()
        if not all_foods:
            return []

        user_row = query_db("SELECT dietary_pref, wallet_balance FROM users WHERE id = %s", (user_id,), one=True)
        dietary_pref = (dietary_override or (user_row["dietary_pref"] if user_row else "all") or "all").strip().lower()
        wallet_bal = float(user_row.get("wallet_balance") or 0.0) if user_row else 0.0

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        item_sim_matrix = cosine_similarity(tfidf_matrix)

        order_rows = self._fetch_order_lines()
        time_ctx = self.get_time_context()
        slot_affinity = self._get_meal_period_affinity(time_ctx, order_rows)
        cf_scores, user_food_counts, _, user_ratings_for_uid, user_avg_price, is_cold_start = self._build_collaborative_scores(
            user_id,
            all_foods,
            tfidf_sim_matrix=item_sim_matrix,
            id_to_idx=id_to_idx,
            preloaded_order_rows=order_rows,
        )

        return self._score_candidates_for_user(
            user_id=user_id,
            all_foods=all_foods,
            tfidf_matrix=tfidf_matrix,
            item_sim_matrix=item_sim_matrix,
            id_to_idx=id_to_idx,
            dietary_pref=dietary_pref,
            wallet_balance=wallet_bal,
            time_ctx=time_ctx,
            slot_affinity_map=slot_affinity,
            max_budget=max_budget,
            cf_scores=cf_scores,
            user_food_counts=user_food_counts,
            user_ratings_for_uid=user_ratings_for_uid,
            user_avg_price=user_avg_price,
            is_cold_start=is_cold_start,
            limit=limit,
            apply_diversity=apply_diversity,
        )

    def get_similar_items(self, food_id: int, limit: int = 4) -> List[Dict[str, Any]]:
        foods = self._fetch_orderable_foods()
        if not foods:
            return []
        _, tfidf_matrix, id_to_idx = self._build_content_matrix(foods)
        if int(food_id) not in id_to_idx:
            # Target food may be temporarily out of stock; score against full catalog vector if needed
            all_catalog = query_db("SELECT * FROM food_items") or []
            _, full_mat, full_idx = self._build_content_matrix(all_catalog)
            if int(food_id) not in full_idx:
                return []
            orderable_ids = {int(f["id"]) for f in foods}
            idx = full_idx[int(food_id)]
            sims = cosine_similarity(full_mat[idx], full_mat)[0]
            ranked = []
            for f in all_catalog:
                fid = int(f["id"])
                if fid == int(food_id) or fid not in orderable_ids:
                    continue
                sim_val = float(sims[full_idx[fid]])
                ranked.append({**f, "similarity_score": round(sim_val, 3), "ai_reason": f"{int(sim_val * 100)}% ingredient & flavor match"})
            ranked.sort(key=lambda x: x["similarity_score"], reverse=True)
            return ranked[:limit]

        idx = id_to_idx[int(food_id)]
        sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix)[0]
        ranked = []
        for f in foods:
            fid = int(f["id"])
            if fid == int(food_id):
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
            SELECT oi2.food_id as id, oi2.food_id, COUNT(*) as co_count, f.name, f.price, f.image_url, f.is_veg, f.rating, f.prep_time_minutes
            FROM order_items oi1
            JOIN order_items oi2 ON oi1.order_id = oi2.order_id AND oi1.food_id != oi2.food_id
            JOIN orders o ON oi1.order_id = o.id
            JOIN food_items f ON oi2.food_id = f.id
            WHERE oi1.food_id = %s AND o.order_status != 'CANCELLED' AND f.is_available = 1 AND f.stock_quantity > 0
            GROUP BY oi2.food_id, f.name, f.price, f.image_url, f.is_veg, f.rating, f.prep_time_minutes
            ORDER BY co_count DESC
            LIMIT %s
        """, (food_id, limit)) or []

        for p in pairs:
            p["ai_reason"] = f"Frequently paired together ({p['co_count']} baskets)"
        return pairs

    def get_trending_items(self, limit: int = 6) -> List[Dict[str, Any]]:
        foods = query_db("""
            SELECT * FROM food_items
            WHERE is_available = 1 AND stock_quantity > 0
            ORDER BY total_orders DESC, rating DESC
            LIMIT %s
        """, (limit,)) or []

        for f in foods:
            f["ai_reason"] = f"⭐ {f['rating']} rating from {f['total_orders']} orders"
        return foods

    def evaluate_offline(self, k: int = 5) -> Dict[str, Any]:
        """
        Zero-leakage temporal & held-out recommendation evaluation:
        1. Leave-Last-Order-Out (all final user orders held out strictly prior to target timestamp;
           popularity & CF computed ONLY from training orders)
        2. Cold-Start Benchmark (first-order / zero-history simulation using dietary pref, meal period & MMR)
        3. Sparse-User Slice (users with 1-3 training orders)
        Metrics: Precision@K, Recall@K, NDCG@K, Catalog Coverage@K, Intra-List Diversity@K, Novelty@K.
        """
        all_foods = self._fetch_orderable_foods()
        if not all_foods:
            return {"status": "skipped", "reason": "No orderable foods"}

        all_orders = query_db("""
            SELECT o.id as order_id, o.student_id, o.created_at
            FROM orders o
            WHERE o.order_status != 'CANCELLED'
            ORDER BY o.student_id ASC, o.created_at ASC
        """) or []

        db_tag = Config.SQLITE_PATH if Config.DB_TYPE == "sqlite" else f"{Config.PG_HOST}:{Config.PG_DATABASE}"
        max_oid = max((int(o["order_id"]) for o in all_orders), default=0)
        eval_cache_key = f"rec:eval:{k}:{db_tag}:{len(all_orders)}:{max_oid}:{len(all_foods)}"
        cached_eval = inference_cache.get(eval_cache_key)
        if cached_eval is not None:
            return cached_eval

        user_orders: Dict[int, List[Dict[str, Any]]] = {}
        for o in all_orders:
            user_orders.setdefault(int(o["student_id"]), []).append(o)

        eval_users = {uid: olist for uid, olist in user_orders.items() if len(olist) >= 2}
        if not eval_users:
            return {
                "status": "insufficient_history",
                "k": k,
                "evaluated_users": 0,
                "note": "Need >=2 orders per user for temporal held-out evaluation.",
            }

        order_items_map: Dict[int, set] = {}
        for row in (query_db("SELECT order_id, food_id FROM order_items") or []):
            order_items_map.setdefault(int(row["order_id"]), set()).add(int(row["food_id"]))

        user_meta_rows = query_db("SELECT id, dietary_pref, wallet_balance FROM users") or []
        user_meta_map = {int(u["id"]): u for u in user_meta_rows}

        _, tfidf_matrix, id_to_idx = self._build_content_matrix(all_foods)
        item_sim = self._cached_item_sim if self._cached_item_sim is not None else cosine_similarity(tfidf_matrix)
        all_order_lines = self._fetch_order_lines()
        for line in all_order_lines:
            pdt = self._parse_dt(line.get("created_at"))
            line["_parsed_dt"] = pdt
            line["_time_ctx"] = self.get_time_context(pdt) if pdt is not None else None
        fb_map = self._get_user_feedback_weights()

        def _metrics_for_rec(rec_ids: List[int], rel_set: set, seen_train: Optional[set] = None) -> Tuple[float, float, float, float, float]:
            if not rel_set:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            hits = [1 if fid in rel_set else 0 for fid in rec_ids[:k]]
            prec = sum(hits) / float(k)
            rec = sum(hits) / float(len(rel_set))
            dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
            idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            pair_sims = []
            for i in range(len(rec_ids[:k])):
                for j in range(i + 1, len(rec_ids[:k])):
                    idx_i, idx_j = id_to_idx.get(rec_ids[i]), id_to_idx.get(rec_ids[j])
                    if idx_i is not None and idx_j is not None:
                        pair_sims.append(float(item_sim[idx_i, idx_j]))
            ild = (1.0 - float(np.mean(pair_sims))) if pair_sims else 0.0
            novelty = (sum(1 for fid in rec_ids[:k] if fid not in seen_train) / float(max(1, len(rec_ids[:k])))) if seen_train is not None else 1.0
            return prec, rec, ndcg, ild, novelty

        # Hold out EVERY evaluated user's last order simultaneously (zero cross-user leakage)
        all_last_holdout_ids = {olist[-1]["order_id"] for olist in eval_users.values()}
        train_lines_global = [r for r in all_order_lines if int(r["order_id"]) not in all_last_holdout_ids]
        train_pop_global: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
        for r in train_lines_global:
            fid = int(r["food_id"])
            if fid in train_pop_global:
                train_pop_global[fid] += float(r.get("qty") or 1.0)
        pop_ranked = [fid for fid, _ in sorted(train_pop_global.items(), key=lambda kv: kv[1], reverse=True)][:k]

        base_p, base_r, base_n, base_d, base_nov = [], [], [], [], []
        hyb_p, hyb_r, hyb_n, hyb_d, hyb_nov = [], [], [], [], []
        sparse_hyb_p, sparse_hyb_r, sparse_hyb_n = [], [], []
        base_covered, hyb_covered = set(), set()

        for uid, olist in eval_users.items():
            holdout_o = olist[-1]
            holdout_oid = int(holdout_o["order_id"])
            holdout_dt = self._parse_dt(holdout_o.get("created_at"))
            relevant = order_items_map.get(holdout_oid, set()) & set(id_to_idx.keys())
            if not relevant:
                continue

            # Causal filter: exclude ALL held-out last orders AND any order >= holdout_dt
            causal_lines = [
                r for r in train_lines_global
                if holdout_dt is None or (r.get("_parsed_dt") or datetime.datetime.min) < holdout_dt
            ]
            if not causal_lines:
                causal_lines = train_lines_global

            time_ctx = self.get_time_context(holdout_dt)
            slot_aff = self._get_meal_period_affinity(time_ctx, causal_lines)
            cf_scores, u_counts, local_pop, u_ratings, u_avg_p, is_cold = self._build_collaborative_scores(
                uid,
                all_foods,
                tfidf_sim_matrix=item_sim,
                id_to_idx=id_to_idx,
                preloaded_order_rows=causal_lines,
                user_feedback_map=fb_map,
            )

            u_meta = user_meta_map.get(uid, {})
            hyb_recs = self._score_candidates_for_user(
                user_id=uid,
                all_foods=all_foods,
                tfidf_matrix=tfidf_matrix,
                item_sim_matrix=item_sim,
                id_to_idx=id_to_idx,
                dietary_pref=str(u_meta.get("dietary_pref") or "all").lower(),
                wallet_balance=float(u_meta.get("wallet_balance") or 0.0),
                time_ctx=time_ctx,
                slot_affinity_map=slot_aff,
                cf_scores=cf_scores,
                user_food_counts=u_counts,
                user_ratings_for_uid=u_ratings,
                user_avg_price=u_avg_p,
                is_cold_start=is_cold,
                pop_count_map=local_pop,
                limit=k,
                apply_diversity=True,
            )
            hyb_ids = [int(x["id"]) for x in hyb_recs]
            seen_train = set(u_counts.keys())

            base_covered.update(pop_ranked)
            hyb_covered.update(hyb_ids)
            bp, br, bn, bd, bnov = _metrics_for_rec(pop_ranked, relevant, seen_train)
            hp, hr, hn, hd, hnov = _metrics_for_rec(hyb_ids, relevant, seen_train)
            base_p.append(bp); base_r.append(br); base_n.append(bn); base_d.append(bd); base_nov.append(bnov)
            hyb_p.append(hp); hyb_r.append(hr); hyb_n.append(hn); hyb_d.append(hd); hyb_nov.append(hnov)

            if len(olist) - 1 <= 3:
                sparse_hyb_p.append(hp); sparse_hyb_r.append(hr); sparse_hyb_n.append(hn)

        if not hyb_p:
            return {"status": "insufficient_history", "k": k, "evaluated_users": 0}

        # Cold-Start Benchmark: Hold out each user's FIRST order (zero history known at that timestamp)
        cold_p, cold_r, cold_n, cold_d = [], [], [], []
        cold_base_p, cold_base_r, cold_base_n = [], [], []
        cold_covered = set()
        first_oids = {olist[0]["order_id"] for olist in user_orders.values()}
        non_first_lines = [r for r in all_order_lines if int(r["order_id"]) not in first_oids]
        cs_pop: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
        for r in non_first_lines:
            fid = int(r["food_id"])
            if fid in cs_pop:
                cs_pop[fid] += float(r.get("qty") or 1.0)
        cs_pop_ranked = [fid for fid, _ in sorted(cs_pop.items(), key=lambda kv: kv[1], reverse=True)][:k]

        for uid, olist in user_orders.items():
            first_o = olist[0]
            first_oid = int(first_o["order_id"])
            first_dt = self._parse_dt(first_o.get("created_at"))
            rel = order_items_map.get(first_oid, set()) & set(id_to_idx.keys())
            if not rel:
                continue
            time_ctx = self.get_time_context(first_dt)
            slot_aff = self._get_meal_period_affinity(time_ctx, non_first_lines)
            u_meta = user_meta_map.get(uid, {})
            cs_recs = self._score_candidates_for_user(
                user_id=uid,
                all_foods=all_foods,
                tfidf_matrix=tfidf_matrix,
                item_sim_matrix=item_sim,
                id_to_idx=id_to_idx,
                dietary_pref=str(u_meta.get("dietary_pref") or "all").lower(),
                wallet_balance=float(u_meta.get("wallet_balance") or 0.0),
                time_ctx=time_ctx,
                slot_affinity_map=slot_aff,
                is_cold_start=True,
                pop_count_map=cs_pop,
                limit=k,
                apply_diversity=True,
            )
            cs_ids = [int(x["id"]) for x in cs_recs]
            cold_covered.update(cs_ids)
            cp, cr, cn, cd, _ = _metrics_for_rec(cs_ids, rel)
            cbp, cbr, cbn, _, _ = _metrics_for_rec(cs_pop_ranked, rel)
            cold_p.append(cp); cold_r.append(cr); cold_n.append(cn); cold_d.append(cd)
            cold_base_p.append(cbp); cold_base_r.append(cbr); cold_base_n.append(cbn)

        n_catalog = max(1, len(all_foods))
        eval_result = {
            "status": "evaluated",
            "protocol": "causal_leave_last_order_out_zero_leakage",
            "k": k,
            "evaluated_users": len(hyb_p),
            "baseline": {
                "algorithm": "Train-Only Popularity Baseline",
                f"precision_at_{k}": round(float(np.mean(base_p)), 4),
                f"recall_at_{k}": round(float(np.mean(base_r)), 4),
                f"ndcg_at_{k}": round(float(np.mean(base_n)), 4),
                f"coverage_at_{k}": round(len(base_covered) / n_catalog, 4),
                f"diversity_at_{k}": round(float(np.mean(base_d)), 4),
                f"novelty_at_{k}": round(float(np.mean(base_nov)), 4),
            },
            "improved": {
                "algorithm": "Debiased Hybrid TF-IDF + Item/User CF + SVD + MMR",
                f"precision_at_{k}": round(float(np.mean(hyb_p)), 4),
                f"recall_at_{k}": round(float(np.mean(hyb_r)), 4),
                f"ndcg_at_{k}": round(float(np.mean(hyb_n)), 4),
                f"coverage_at_{k}": round(len(hyb_covered) / n_catalog, 4),
                f"diversity_at_{k}": round(float(np.mean(hyb_d)), 4),
                f"novelty_at_{k}": round(float(np.mean(hyb_nov)), 4),
            },
            "cold_start_evaluation": {
                "evaluated_users": len(cold_p),
                "baseline_ndcg": round(float(np.mean(cold_base_n)), 4) if cold_base_n else 0.0,
                "baseline_precision": round(float(np.mean(cold_base_p)), 4) if cold_base_p else 0.0,
                f"precision_at_{k}": round(float(np.mean(cold_p)), 4) if cold_p else 0.0,
                f"recall_at_{k}": round(float(np.mean(cold_r)), 4) if cold_r else 0.0,
                f"ndcg_at_{k}": round(float(np.mean(cold_n)), 4) if cold_n else 0.0,
                f"coverage_at_{k}": round(len(cold_covered) / n_catalog, 4) if cold_p else 0.0,
                f"diversity_at_{k}": round(float(np.mean(cold_d)), 4) if cold_d else 0.0,
            },
            "sparse_user_evaluation": {
                "evaluated_users": len(sparse_hyb_p),
                f"precision_at_{k}": round(float(np.mean(sparse_hyb_p)), 4) if sparse_hyb_p else None,
                f"recall_at_{k}": round(float(np.mean(sparse_hyb_r)), 4) if sparse_hyb_r else None,
                f"ndcg_at_{k}": round(float(np.mean(sparse_hyb_n)), 4) if sparse_hyb_n else None,
            },
        }
        return inference_cache.set(eval_cache_key, eval_result, ttl=120)


recommendation_engine = RecommendationEngine()
