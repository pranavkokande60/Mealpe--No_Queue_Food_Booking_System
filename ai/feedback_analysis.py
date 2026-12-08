import os
import re
import json
import difflib
from typing import Dict, List, Any, Tuple
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from config import Config
from database.db import query_db
from ai.model_registry import model_registry


class LexiconSignalTransformer(BaseEstimator, TransformerMixin):
    """Extracts negation-aware polarity & neutral cue counts for scikit-learn FeatureUnion."""

    NEUTRAL_CUES = {
        "okay", "ok", "average", "normal", "standard", "decent", "moderate",
        "ordinary", "acceptable", "fine", "neither", "nothing", "alright",
    }

    def __init__(self, pos_words, neg_words, aspect_keywords):
        self.pos_words = pos_words
        self.neg_words = neg_words
        self.aspect_keywords = aspect_keywords

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        aspects = sorted(self.aspect_keywords.keys())
        for text in X:
            toks = re.findall(r"[a-z0-9_]+", str(text).lower())
            pos_hits = sum(1 for t in toks if t in self.pos_words)
            neg_hits = sum(1 for t in toks if t in self.neg_words)
            negated_pos = sum(1 for t in toks if t.startswith("not_") and t[4:] in self.pos_words)
            negated_neg = sum(1 for t in toks if t.startswith("not_") and t[4:] in self.neg_words)
            neu_hits = sum(1 for t in toks if t in self.NEUTRAL_CUES)

            eff_pos = pos_hits + negated_neg
            eff_neg = neg_hits + negated_pos
            asp_counts = [sum(1 for t in toks if t in self.aspect_keywords[a]) for a in aspects]
            feats.append([float(eff_pos), float(eff_neg), float(eff_pos - eff_neg), float(neu_hits), float(negated_pos), float(negated_neg)] + [float(c) for c in asp_counts])
        return np.asarray(feats, dtype=float)


class FeedbackAnalysisEngine:
    """
    NLP Aspect-Based Sentiment Analysis (ABSA) Engine:
    - Maintains 7 core operational aspects: Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity
    - Uses negation-tagged preprocessing + word & char_wb TF-IDF FeatureUnion + LogisticRegression/SVM
    - Resilient to typos via character n-grams & difflib fuzzy matching
    - Evaluates Aspect & Sentiment classifiers on labelled benchmark dataset (Precision, Recall, F1, Confusion Matrix)
    - Computes live DB aspect-sentiment breakdowns, declining-dish alerts, and actionable admin suggestions
    """

    MODEL_VERSION = "2.2.0"
    ARTIFACT_NAME = "sentiment_model.pkl"
    BENCHMARK_PATH = os.path.join(os.path.dirname(__file__), "datasets", "sentiment_eval_benchmark.json")

    ASPECTS = ["Taste", "Price", "Waiting Time", "Quality", "Cleanliness", "Service", "Quantity"]
    SENTIMENTS = ["POSITIVE", "NEUTRAL", "NEGATIVE"]

    ASPECT_KEYWORDS = {
        "Taste": ["taste", "tasty", "delicious", "yummy", "flavour", "flavor", "spicy", "bland", "salty", "sweet", "chutney", "sambar", "sambhar", "masala", "crispy", "aroma"],
        "Price": ["price", "pricing", "cheap", "expensive", "affordable", "cost", "costly", "overpriced", "pocket", "worth", "value", "money", "rupees", "budget", "rate"],
        "Waiting Time": ["time", "wait", "waiting", "delay", "delayed", "queue", "line", "slow", "fast", "quick", "minutes", "mins", "rush", "speed", "pickup", "jam"],
        "Cleanliness": ["clean", "cleanliness", "hygiene", "hygienic", "unhygienic", "dirty", "table", "tables", "dust", "dusty", "floor", "neat", "messy", "wash", "sanitized", "sticky", "cutlery", "gloves"],
        "Quality": ["quality", "stale", "fresh", "freshness", "cheese", "oil", "oily", "greasy", "burnt", "cold", "raw", "undercooked", "overcooked", "soggy", "steamed"],
        "Service": ["service", "staff", "polite", "rude", "rudely", "friendly", "behavior", "counter", "chef", "helpful", "cashier", "courteous", "crew"],
        "Quantity": ["quantity", "portion", "portions", "size", "filling", "enough", "small", "smaller", "large", "heavy", "less", "generous", "tiny", "half"],
    }

    POSITIVE_WORDS = {
        "good", "great", "excellent", "amazing", "delicious", "tasty", "yummy", "fast",
        "love", "loved", "super", "superb", "best", "affordable", "crisp", "crispy",
        "friendly", "fresh", "perfect", "clean", "neat", "generous", "helpful",
        "authentic", "top", "satisfying", "satisfied", "polite", "courteous", "sanitized",
        "spotless", "quick", "reasonable", "smooth", "hot", "awesome",
    }

    NEGATIVE_WORDS = {
        "bad", "terrible", "worst", "slow", "oily", "greasy", "cold", "stale", "delay",
        "delayed", "dirty", "messy", "rude", "rudely", "expensive", "costly", "overpriced",
        "less", "small", "smaller", "tiny", "burnt", "salty", "bland", "undercooked",
        "overcooked", "soggy", "raw", "crowded", "long", "disappointed", "poor",
        "unhygienic", "unbearable", "unacceptable", "sticky", "tasteless", "bitter",
    }

    NEGATION_WORDS = {"not", "no", "never", "hardly", "barely", "neither", "wasnt", "isnt", "didnt", "dont", "cant"}

    def __init__(self):
        self.sentiment_clf = None
        self.aspect_clf = None
        self.metadata: Dict[str, Any] = {}
        self._all_vocab = sorted({kw for kws in self.ASPECT_KEYWORDS.values() for kw in kws} | self.POSITIVE_WORDS | self.NEGATIVE_WORDS)
        self._load_or_train_model()

    def _load_benchmark_dataset(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.BENCHMARK_PATH):
            return []
        try:
            with open(self.BENCHMARK_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [d for d in data if d.get("text") and d.get("aspect") in self.ASPECTS and d.get("sentiment") in self.SENTIMENTS]
        except Exception:
            return []

    @classmethod
    def _preprocess_negations(cls, text: str) -> str:
        """Normalizes contractions and binds negation tokens to next 2 words (e.g. not_good)."""
        cleaned = re.sub(r"n['’]t\b", " not", text.lower())
        tokens = re.findall(r"[a-z0-9]+", cleaned)
        out = []
        neg_window = 0
        for tok in tokens:
            if tok in cls.NEGATION_WORDS:
                out.append(tok)
                neg_window = 2
            elif neg_window > 0:
                out.append(f"not_{tok}")
                neg_window -= 1
            else:
                out.append(tok)
        return " ".join(out)

    def _fuzzy_normalize_tokens(self, tokens: List[str]) -> List[str]:
        normalized = []
        for t in tokens:
            if len(t) >= 5 and t not in self._all_vocab:
                match = difflib.get_close_matches(t, self._all_vocab, n=1, cutoff=0.82)
                normalized.append(match[0] if match else t)
            else:
                normalized.append(t)
        return normalized

    def _legacy_keyword_predict(self, text: str) -> Tuple[str, str]:
        lower_text = text.lower()
        words = set(re.findall(r"\w+", lower_text))
        detected_aspect = "General"
        max_matches = 0
        for asp, kws in self.ASPECT_KEYWORDS.items():
            m = sum(1 for kw in kws if kw in lower_text)
            if m > max_matches:
                max_matches = m
                detected_aspect = asp
        pos = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        if pos > neg:
            sent = "POSITIVE"
        elif neg > pos:
            sent = "NEGATIVE"
        else:
            sent = "NEUTRAL"
        return detected_aspect, sent

    @classmethod
    def _build_tfidf_union(cls) -> FeatureUnion:
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
            ("lex", LexiconSignalTransformer(cls.POSITIVE_WORDS, cls.NEGATIVE_WORDS, cls.ASPECT_KEYWORDS)),
        ])

    def _load_or_train_model(self):
        bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
        if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION:
            self.sentiment_clf = bundle.get("sentiment_clf")
            self.aspect_clf = bundle.get("aspect_clf")
            self.metadata = bundle.get("metadata", {})
            if self.sentiment_clf is not None and self.aspect_clf is not None:
                return
        self.train_and_evaluate()

    def train_and_evaluate(self) -> Dict[str, Any]:
        """
        Trains TF-IDF + LogisticRegression & LinearSVC on the labelled benchmark dataset,
        compares against legacy keyword baseline with 5-fold Stratified CV, and saves best models.
        """
        data = self._load_benchmark_dataset()
        if len(data) < 30:
            return {"status": "skipped", "reason": "Labelled sentiment benchmark missing or too small"}

        raw_texts = [d["text"] for d in data]
        proc_texts = [self._preprocess_negations(t) for t in raw_texts]
        y_aspect = np.array([d["aspect"] for d in data])
        y_sent = np.array([d["sentiment"] for d in data])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # 1. Legacy Keyword Baseline Evaluation (text-only on benchmark)
        leg_asp_preds, leg_sent_preds = [], []
        for t in raw_texts:
            a, s = self._legacy_keyword_predict(t)
            leg_asp_preds.append(a if a in self.ASPECTS else "Taste")
            leg_sent_preds.append(s)

        b_sent_acc = accuracy_score(y_sent, leg_sent_preds)
        b_sent_p, b_sent_r, b_sent_f1, _ = precision_recall_fscore_support(y_sent, leg_sent_preds, average="weighted", zero_division=0)
        b_asp_acc = accuracy_score(y_aspect, leg_asp_preds)
        b_asp_p, b_asp_r, b_asp_f1, _ = precision_recall_fscore_support(y_aspect, leg_asp_preds, average="weighted", zero_division=0)

        baseline_metrics = {
            "algorithm": "Legacy Keyword & Word-Set Matching Baseline",
            "sentiment_accuracy": round(float(b_sent_acc), 4),
            "sentiment_precision": round(float(b_sent_p), 4),
            "sentiment_recall": round(float(b_sent_r), 4),
            "sentiment_f1": round(float(b_sent_f1), 4),
            "aspect_accuracy": round(float(b_asp_acc), 4),
            "aspect_f1": round(float(b_asp_f1), 4),
        }

        def _cv_eval(clf_factory, y_arr, labels_list):
            y_true_all, y_pred_all = [], []
            for tr, te in skf.split(proc_texts, y_arr):
                pipe = Pipeline([("feats", self._build_tfidf_union()), ("clf", clf_factory())])
                X_tr = [proc_texts[i] for i in tr]
                X_te = [proc_texts[i] for i in te]
                pipe.fit(X_tr, y_arr[tr])
                preds = pipe.predict(X_te)
                y_true_all.extend(y_arr[te])
                y_pred_all.extend(preds)
            acc = accuracy_score(y_true_all, y_pred_all)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true_all, y_pred_all, average="weighted", zero_division=0)
            cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_list).tolist()
            return {
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "confusion_matrix": cm,
                "labels": labels_list,
            }

        # 2. Benchmark TF-IDF + LogisticRegression vs TF-IDF + LinearSVC
        lr_sent_eval = _cv_eval(lambda: LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42), y_sent, self.SENTIMENTS)
        svm_sent_eval = _cv_eval(lambda: LinearSVC(C=1.2, class_weight="balanced", random_state=42), y_sent, self.SENTIMENTS)
        lr_asp_eval = _cv_eval(lambda: LogisticRegression(C=4.0, max_iter=1000, random_state=42), y_aspect, self.ASPECTS)
        svm_asp_eval = _cv_eval(lambda: LinearSVC(C=1.5, random_state=42), y_aspect, self.ASPECTS)

        # Pick best sentiment classifier (prefer LogisticRegression when tied for calibrated probabilities)
        use_svm_sent = svm_sent_eval["f1_score"] > lr_sent_eval["f1_score"] + 0.015
        win_sent_eval = svm_sent_eval if use_svm_sent else lr_sent_eval
        win_sent_name = "TF-IDF (Word+Char) + LinearSVC" if use_svm_sent else "TF-IDF (Word+Char) + LogisticRegression"

        use_svm_asp = svm_asp_eval["f1_score"] > lr_asp_eval["f1_score"] + 0.015
        win_asp_eval = svm_asp_eval if use_svm_asp else lr_asp_eval
        win_asp_name = "TF-IDF (Word+Char) + LinearSVC" if use_svm_asp else "TF-IDF (Word+Char) + LogisticRegression"

        self.sentiment_clf = Pipeline([
            ("feats", self._build_tfidf_union()),
            ("clf", LinearSVC(C=1.2, class_weight="balanced", random_state=42) if use_svm_sent else LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        self.sentiment_clf.fit(proc_texts, y_sent)

        self.aspect_clf = Pipeline([
            ("feats", self._build_tfidf_union()),
            ("clf", LinearSVC(C=1.5, random_state=42) if use_svm_asp else LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
        ])
        self.aspect_clf.fit(proc_texts, y_aspect)

        combined_metrics = {
            "algorithm": f"Sentiment: {win_sent_name} | Aspect: {win_asp_name}",
            "accuracy": win_sent_eval["accuracy"],
            "precision": win_sent_eval["precision"],
            "recall": win_sent_eval["recall"],
            "f1_score": win_sent_eval["f1_score"],
            "confusion_matrix": win_sent_eval["confusion_matrix"],
            "labels": self.SENTIMENTS,
            "aspect_accuracy": win_asp_eval["accuracy"],
            "aspect_f1": win_asp_eval["f1_score"],
            "aspect_confusion_matrix": win_asp_eval["confusion_matrix"],
        }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": combined_metrics["algorithm"],
            "dataset_info": {
                "source": "labelled_benchmark_dataset",
                "benchmark_file": "ai/datasets/sentiment_eval_benchmark.json",
                "total_labelled_samples": len(data),
                "cv_protocol": "5-fold StratifiedKFold",
            },
            "metrics": combined_metrics,
            "baseline_metrics": baseline_metrics,
            "model_comparison": [
                {"model": "Baseline Keyword Matching", "sentiment_f1": baseline_metrics["sentiment_f1"], "aspect_f1": baseline_metrics["aspect_f1"]},
                {"model": "TF-IDF + LogisticRegression", "sentiment_f1": lr_sent_eval["f1_score"], "aspect_f1": lr_asp_eval["f1_score"]},
                {"model": "TF-IDF + LinearSVC", "sentiment_f1": svm_sent_eval["f1_score"], "aspect_f1": svm_asp_eval["f1_score"]},
            ],
        }

        bundle = {
            "version": self.MODEL_VERSION,
            "sentiment_clf": self.sentiment_clf,
            "aspect_clf": self.aspect_clf,
            "metadata": self.metadata,
        }
        model_registry.register_model(
            model_key="sentiment_analysis",
            artifact_filename=self.ARTIFACT_NAME,
            model_obj=bundle,
            version=self.MODEL_VERSION,
            algorithm=combined_metrics["algorithm"],
            hyperparameters={"word_ngram": [1, 2], "char_wb_ngram": [3, 5]},
            feature_names=["negation_tagged_tfidf_word_and_char"],
            dataset_info=self.metadata["dataset_info"],
            metrics=combined_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={"model_comparison": self.metadata["model_comparison"]},
        )
        return self.metadata

    def analyze_detailed(self, text: str, rating: int = 5) -> Dict[str, Any]:
        """
        Performs multi-aspect detection and negation-resilient sentiment prediction.
        """
        raw = (text or "").strip()
        if not raw or len(re.findall(r"[a-zA-Z]{2,}", raw)) == 0:
            sent = "POSITIVE" if rating >= 4 else ("NEGATIVE" if rating <= 2 else "NEUTRAL")
            return {
                "primary_aspect": "General",
                "aspects_detected": ["General"],
                "sentiment": sent,
                "confidence": 0.5,
            }

        raw_tokens = re.findall(r"[a-zA-Z0-9]+", raw.lower())
        norm_tokens = self._fuzzy_normalize_tokens(raw_tokens)
        norm_text = " ".join(norm_tokens)
        proc = self._preprocess_negations(norm_text)

        # Detect all matching aspects via fuzzy-normalized keywords + ML classifier
        matched_aspects = []
        aspect_scores: Dict[str, float] = {}
        for asp, kws in self.ASPECT_KEYWORDS.items():
            hits = sum(1 for t in norm_tokens if t in kws)
            if hits > 0:
                matched_aspects.append(asp)
                aspect_scores[asp] = float(hits)

        if self.aspect_clf is not None:
            ml_aspect = str(self.aspect_clf.predict([proc])[0])
            if hasattr(self.aspect_clf, "predict_proba"):
                probs = self.aspect_clf.predict_proba([proc])[0]
                classes = list(self.aspect_clf.classes_)
                for c, p in zip(classes, probs):
                    aspect_scores[c] = aspect_scores.get(c, 0.0) + float(p) * 1.5
                    if p >= 0.28 and c not in matched_aspects:
                        matched_aspects.append(c)
            if not matched_aspects:
                matched_aspects = [ml_aspect]

        primary_aspect = (
            max(aspect_scores.items(), key=lambda x: x[1])[0]
            if aspect_scores else (matched_aspects[0] if matched_aspects else "General")
        )

        # ML Sentiment prediction blended carefully with strong star-rating bounds
        sentiment = "NEUTRAL"
        confidence = 0.70
        if self.sentiment_clf is not None:
            ml_sent = str(self.sentiment_clf.predict([proc])[0])
            sentiment = ml_sent
            if hasattr(self.sentiment_clf, "predict_proba"):
                probs = self.sentiment_clf.predict_proba([proc])[0]
                confidence = round(float(np.max(probs)), 3)

        # Star-rating consistency safeguard for extreme ratings (1-2 vs 5)
        if rating <= 2 and sentiment != "NEGATIVE":
            sentiment = "NEGATIVE"
        elif rating == 5 and sentiment == "NEUTRAL" and not any(w in norm_tokens for w in self.NEGATIVE_WORDS):
            sentiment = "POSITIVE"

        return {
            "primary_aspect": primary_aspect,
            "aspects_detected": matched_aspects or [primary_aspect],
            "sentiment": sentiment,
            "confidence": confidence,
        }

    def analyze_text(self, text: str, rating: int = 5) -> Tuple[str, str]:
        """Backward-compatible signature returning (primary_aspect, sentiment)."""
        res = self.analyze_detailed(text, rating=rating)
        return res["primary_aspect"], res["sentiment"]

    def get_feedback_analytics(self) -> Dict[str, Any]:
        """
        Aggregates genuine DB feedback into aspect-sentiment breakdown, declining dishes,
        recurring problems, and data-driven admin recommendations.
        """
        feedbacks = query_db("""
            SELECT f.*, u.name as student_name
            FROM feedback f
            JOIN users u ON f.student_id = u.id
            ORDER BY f.created_at DESC
        """) or []

        total = len(feedbacks)
        if total == 0:
            return {
                "total_feedback": 0,
                "avg_rating": 0.0,
                "positive_pct": 0.0,
                "neutral_pct": 0.0,
                "negative_pct": 0.0,
                "aspect_breakdown": [],
                "top_praised": [],
                "top_complaints": [],
                "declining_dishes": [],
                "admin_recommendations": ["Collect student order reviews to unlock live aspect insights."],
                "recent_reviews": [],
                "model_metadata": self.get_model_info(),
            }

        pos_count = sum(1 for f in feedbacks if f["sentiment"] == "POSITIVE")
        neu_count = sum(1 for f in feedbacks if f["sentiment"] == "NEUTRAL")
        neg_count = sum(1 for f in feedbacks if f["sentiment"] == "NEGATIVE")
        avg_rating = round(sum(float(f["rating"]) for f in feedbacks) / total, 2)

        # Aspect x Sentiment matrix from real feedback rows
        aspect_stats: Dict[str, Dict[str, int]] = {}
        praised_msgs: List[str] = []
        complaint_msgs: List[str] = []

        for f in feedbacks:
            asp = f.get("aspect") or "General"
            sent = f.get("sentiment") or "NEUTRAL"
            bucket = aspect_stats.setdefault(asp, {"total": 0, "POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0})
            bucket["total"] += 1
            if sent in ("POSITIVE", "NEUTRAL", "NEGATIVE"):
                bucket[sent] += 1

            comment_txt = (f.get("comment") or "").strip()
            if len(comment_txt) >= 8:
                if sent == "POSITIVE" and len(praised_msgs) < 5:
                    praised_msgs.append(f"[{asp}] {comment_txt[:110]}")
                elif sent == "NEGATIVE" and len(complaint_msgs) < 5:
                    complaint_msgs.append(f"[{asp}] {comment_txt[:110]}")

        aspect_breakdown = []
        for asp, st in sorted(aspect_stats.items(), key=lambda x: x[1]["total"], reverse=True):
            cnt = st["total"]
            aspect_breakdown.append({
                "aspect": asp,
                "count": cnt,
                "percentage": round((cnt / total) * 100.0, 1),
                "positive": st["POSITIVE"],
                "neutral": st["NEUTRAL"],
                "negative": st["NEGATIVE"],
                "neg_rate": round((st["NEGATIVE"] / cnt) * 100.0, 1),
            })

        # Dish-level sentiment tracking via linked order_id -> order_items -> food_items
        dish_feedback_rows = query_db("""
            SELECT fi.id as food_id, fi.name as food_name,
                   AVG(fb.rating) as avg_fb_rating,
                   COUNT(fb.id) as review_cnt,
                   SUM(CASE WHEN fb.sentiment = 'NEGATIVE' THEN 1 ELSE 0 END) as neg_cnt
            FROM feedback fb
            JOIN order_items oi ON fb.order_id = oi.order_id
            JOIN food_items fi ON oi.food_id = fi.id
            GROUP BY fi.id, fi.name
            ORDER BY avg_fb_rating ASC, neg_cnt DESC
        """) or []

        declining_dishes = [
            {
                "food_name": r["food_name"],
                "avg_rating": round(float(r["avg_fb_rating"]), 2),
                "reviews": int(r["review_cnt"]),
                "negative_reviews": int(r["neg_cnt"]),
            }
            for r in dish_feedback_rows
            if float(r["avg_fb_rating"]) < 3.5 or int(r["neg_cnt"]) > 0
        ][:5]

        # Actionable recommendations derived dynamically from aspect negative counts
        admin_recs: List[str] = []
        action_templates = {
            "Waiting Time": "Counter wait complaints detected: stagger pickup slots or add dedicated express pickup desk during 12:30-1:30 PM.",
            "Quality": "Food temperature/freshness issues flagged: audit holding temperatures and batch-fry snacks closer to pickup.",
            "Taste": "Flavor consistency complaints: review spice/salt standardization for highlighted recipes.",
            "Cleanliness": "Dining hygiene feedback flagged: schedule 30-minute table wipe-down sweeps during lunch breaks.",
            "Price": "Price sensitivity noted: promote Value Combos & 10% Food Rescue deals to budget-conscious students.",
            "Service": "Counter handover friction noted: brief staff on rapid PIN lookup and queue communication.",
            "Quantity": "Portion size concern flagged: standardize scoop/ladle portion weights at plating station.",
        }
        for row in aspect_breakdown:
            if row["negative"] > 0 and row["aspect"] in action_templates:
                admin_recs.append(action_templates[row["aspect"]])
        if not admin_recs:
            admin_recs.append("Sentiment across all active feedback aspects is currently healthy; continue routine quality audits.")

        if not praised_msgs:
            praised_msgs = ["Positive reviews will populate here as students rate completed orders."]
        if not complaint_msgs:
            complaint_msgs = ["Zero negative complaints recorded in current feedback logs."]

        return {
            "total_feedback": total,
            "avg_rating": avg_rating,
            "positive_pct": round((pos_count / total) * 100.0, 1),
            "neutral_pct": round((neu_count / total) * 100.0, 1),
            "negative_pct": round((neg_count / total) * 100.0, 1),
            "aspect_breakdown": aspect_breakdown,
            "top_praised": praised_msgs,
            "top_complaints": complaint_msgs,
            "declining_dishes": declining_dishes,
            "admin_recommendations": admin_recs,
            "recent_reviews": feedbacks[:10],
            "model_metadata": self.get_model_info(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        if not self.metadata:
            reg = model_registry.get_model_metadata("sentiment_analysis")
            if reg:
                return reg
        return self.metadata


# Singleton instance
feedback_analyzer = FeedbackAnalysisEngine()
