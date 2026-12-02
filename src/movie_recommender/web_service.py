"""Backend discovery and similarity service serving Hollywood, Bollywood & Punjabi cinema."""

from __future__ import annotations

import html as html_lib
import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .catalog_builder import build_feature_tags
from .hybrid import HybridRecommender
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

PALETTES = [
    ("#F3EFEA", "#2C2A29", "#D95D39"),
    ("#EEF2F6", "#1F2937", "#2563EB"),
    ("#F4F1EA", "#292524", "#B45309"),
    ("#EFF3F0", "#1E293B", "#2F6F4E"),
    ("#F6EFEF", "#27272A", "#9F3A38"),
]


class FilmDiscoveryService:
    """Serves curated discovery, autocomplete, and TF-IDF similarity recommendations."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        cache_path: Path | str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        catalog_path = self.data_dir / "movies_catalog.csv"
        if not catalog_path.exists():
            raise FileNotFoundError(f"Missing catalog: {catalog_path}")

        self.full_catalog = pd.read_csv(catalog_path)
        for col in ("overview", "cast", "director", "runtime", "poster_url", "industry", "language"):
            if col not in self.full_catalog.columns:
                self.full_catalog[col] = ""
            self.full_catalog[col] = self.full_catalog[col].fillna("").astype(str)

        self.full_catalog["movieId"] = self.full_catalog["movieId"].astype(int)
        self.full_catalog["year"] = self.full_catalog["year"].fillna(2000).astype(int)
        self.full_catalog["rating"] = pd.to_numeric(self.full_catalog["rating"], errors="coerce")
        self.full_catalog["rating_count"] = self.full_catalog["rating_count"].fillna(0).astype(int)
        self.full_catalog["primary_genre"] = self.full_catalog["genres"].apply(
            lambda g: str(g).split("|")[0] if g and str(g) != "(no genres listed)" else "Film"
        )

        # Search and recommendations cover every film; no dense N x N matrix.
        self.catalog = self.full_catalog.copy().reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(build_feature_tags(self.catalog))
        self.sim_movie_ids = self.catalog["movieId"].to_numpy()
        self.id_to_sim_pos = {int(mid): i for i, mid in enumerate(self.sim_movie_ids)}
        self.hybrid = HybridRecommender(self.sim_movie_ids, self.tfidf_matrix, pd.read_csv(self.data_dir / "ratings.csv"))
        self.industry_arr = self.catalog["industry"].to_numpy()
        self.rating_arr = self.catalog["rating"].fillna(0).to_numpy()

        self.id_to_idx = {int(mid): idx for idx, mid in enumerate(self.catalog["movieId"])}
        self.full_id_to_idx = {
            int(mid): idx for idx, mid in enumerate(self.full_catalog["movieId"])
        }

        self.cache_path = (
            Path(cache_path) if cache_path is not None else self.data_dir / "metadata_cache.json"
        )
        self._lock = threading.Lock()
        self._meta_cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._meta_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _serialize_row(self, row: Any, match_pct: int | None = None) -> dict[str, Any]:
        mid = int(row.movieId)
        genres_list = [g for g in str(row.genres).split("|") if g and g != "(no genres listed)"]
        rating_val = round(float(row.rating), 1) if pd.notna(row.rating) else None
        badge = f"Similarity {match_pct}/100" if match_pct is not None else (f"★ {rating_val:.1f}" if rating_val is not None else "Not rated")
        cached = self._meta_cache.get(str(mid), {})
        poster = str(getattr(row, "poster_url", "") or cached.get("poster_url") or "")
        director = str(getattr(row, "director", "") or cached.get("director") or "")
        # Take first director cleanly if multiple comma-separated names
        short_director = director.split(",")[0].strip() if director else ""
        return {
            "id": mid,
            "title": str(row.display_title),
            "year": int(row.year),
            "genres": genres_list,
            "primary_genre": str(row.primary_genre),
            "director": short_director,
            "industry": str(row.industry or "Global"),
            "language": str(row.language or "und"),
            "rating": rating_val,
            "match_pct": match_pct,
            "badge": badge,
            "poster_url": poster if poster else f"/api/poster/{mid}?fallback=1",
        }

    def list_genres(self) -> list[str]:
        """Return top curated genres for quick-pick filter pills."""
        counts: dict[str, int] = {}
        for genres in self.catalog["genres"]:
            for g in str(genres).split("|"):
                if g and g != "(no genres listed)":
                    counts[g] = counts.get(g, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return [g for g, _ in ordered[:10]]

    def list_industries(self) -> list[str]:
        """Return region/cinema filter tabs."""
        return ["All", *sorted(self.catalog["industry"].unique())]

    def home_showcase(self) -> dict[str, Any]:
        """Return the Editor's Pick and three curated horizontal rows for the homepage."""
        df = self.catalog[self.catalog["poster_url"].str.len() > 0].copy()

        if df.empty:
            df = self.catalog.copy()
        if df.empty:
            return {"featured": None, "sections": []}

        # Editor's Pick: highlight a celebrated film with director & synopsis
        pick_candidates = ["Andhadhun", "Lagaan", "3 Idiots", "The Shawshank Redemption"]
        featured_row = None
        for name in pick_candidates:
            match = df[df["display_title"].str.lower() == name.lower()]
            if not match.empty:
                featured_row = match.iloc[0]
                break
        if featured_row is None:
            featured_row = df.sort_values("rating", ascending=False).iloc[0]

        featured = self._serialize_row(featured_row)
        raw_overview = str(featured_row["overview"] or "").strip()
        first_sentence = re.split(r"(?<=[.!?])\s+", raw_overview)[0] if raw_overview else ""
        featured["critic_note"] = (
            first_sentence[:145].rstrip("., ") + "."
            if len(first_sentence) > 145
            else (first_sentence or f"A standout {featured['primary_genre'].lower()} feature from {featured['year']}.")
        )

        def pick_rows(subset: pd.DataFrame, limit: int = 8) -> list[dict[str, Any]]:
            scored = subset.assign(
                _score=subset["rating"].fillna(0) * np.log1p(np.maximum(subset["rating_count"], 20))
            ).sort_values("_score", ascending=False)
            return [self._serialize_row(r) for r in scored.head(limit).itertuples(index=False)]

        indian_rows = pick_rows(df[df["industry"] == "Bollywood"], limit=8)
        punjabi_rows = pick_rows(df[df["industry"] == "Punjabi"], limit=8)
        thriller_rows = pick_rows(
            df[
                (df["industry"].isin(["Hollywood", "Global"]))
                & (df["genres"].str.contains("Thriller|Mystery|Crime", case=False, regex=True))
            ],
            limit=8,
        )

        return {
            "featured": featured,
            "sections": [
                {"title": "Acclaimed Indian Cinema", "industry": "Bollywood", "movies": indian_rows},
                {"title": "Punjabi Crowd-Pleasers", "industry": "Punjabi", "movies": punjabi_rows},
                {"title": "Modern Global Thrillers", "industry": "Global", "movies": thriller_rows},
            ],
        }

    def autocomplete(
        self, query: str, industry: str = "All", limit: int = 8
    ) -> list[dict[str, Any]]:
        """Fast title search across Hollywood, Bollywood, and Punjabi films."""
        df = self.catalog
        if industry and industry != "All":
            df = df[df["industry"] == industry]

        q = query.strip()
        if not q:
            subset = df.sort_values(["rating_count", "rating"], ascending=[False, False]).head(
                limit
            )
        else:
            starts_mask = df["display_title"].str.lower().str.startswith(q.lower())
            contains_mask = df["display_title"].str.contains(q, case=False, regex=False)
            subset = df[contains_mask].assign(_starts=starts_mask[contains_mask]).sort_values(
                ["_starts", "rating_count", "rating"], ascending=[False, False, False]
            ).head(limit)
        return [self._serialize_row(row) for row in subset.itertuples(index=False)]

    def curated_grid(
        self,
        industry: str = "All",
        genre: str = "All",
        query: str = "",
        limit: int = 16,
    ) -> list[dict[str, Any]]:
        """Return curated films filtered by industry, genre, and search query."""
        df = self.catalog
        if industry and industry != "All":
            df = df[df["industry"] == industry]
        if genre and genre != "All":
            df = df[df["genres"].str.contains(genre, case=False, regex=False)]
        if query.strip():
            df = df[df["display_title"].str.contains(query.strip(), case=False, regex=False)]

        # Prefer films with verified high-res posters in grid presentation
        has_poster = df["poster_url"].str.len() > 0
        if has_poster.any() and not query.strip():
            df = df[has_poster]

        ranked = df.assign(
            curated_score=df["rating"].fillna(0) * np.log1p(np.maximum(df["rating_count"], 20))
        ).sort_values("curated_score", ascending=False)

        # When showing All Industries with no search query, interleave Hollywood/Bollywood/Punjabi
        if industry == "All" and not query.strip():
            buckets = [
                ranked[ranked["industry"] == ind].head(limit).itertuples(index=False)
                for ind in sorted(ranked["industry"].unique())
            ]
            mixed: list[Any] = []
            iters = [iter(b) for b in buckets]
            while len(mixed) < limit and iters:
                next_iters = []
                for it in iters:
                    item = next(it, None)
                    if item is not None:
                        mixed.append(item)
                        next_iters.append(it)
                        if len(mixed) >= limit:
                            break
                iters = next_iters
            return [self._serialize_row(row) for row in mixed]

        return [self._serialize_row(row) for row in ranked.head(limit).itertuples(index=False)]

    def recommend_similar(self, movie_id: int, limit: int = 12) -> list[dict[str, Any]]:
        """Recommend culturally and stylistically aligned films via TF-IDF cosine similarity."""
        if movie_id not in self.id_to_sim_pos:
            return self.curated_grid(limit=limit)

        seed_pos = self.id_to_sim_pos[movie_id]
        seed_row = self.catalog.iloc[self.id_to_idx[movie_id]]
        seed_industry = str(seed_row["industry"])

        sims = cosine_similarity(self.tfidf_matrix[seed_pos], self.tfidf_matrix).ravel()
        same_industry_bonus = np.where(
            (self.industry_arr == seed_industry) & (self.industry_arr != "Global"), 0.14, 0.0
        )
        combined = sims + same_industry_bonus + 0.03 * (self.rating_arr / 5.0)
        combined[seed_pos] = -1.0

        top_positions = np.argsort(combined)[::-1][:limit]
        results: list[dict[str, Any]] = []
        for pos in top_positions:
            cand_id = int(self.sim_movie_ids[pos])
            if cand_id == movie_id or cand_id not in self.id_to_idx:
                continue
            cand_row = self.catalog.iloc[self.id_to_idx[cand_id]]
            raw_sim = float(sims[pos])
            # This is a content similarity score, never a probability of liking.
            match_pct = int(round(np.clip(raw_sim, 0.0, 1.0) * 100))
            results.append(self._serialize_row(cand_row, match_pct=match_pct))
        return results

    def personalized(self, liked_ids, mode="hybrid", limit=12, genre="All", industry="All"):
        scores, content, collaborative, weights = self.hybrid.scores(liked_ids, mode)
        allowed = ~self.catalog.movieId.isin(liked_ids).to_numpy()
        if genre != "All":
            allowed &= self.catalog.genres.fillna("").apply(lambda value: genre in value.split("|")).to_numpy()
        if industry != "All":
            allowed &= (self.industry_arr == industry)
        candidates = np.flatnonzero(allowed)
        ranked = candidates[np.lexsort((self.sim_movie_ids[candidates], -scores[candidates]))[:limit]]
        seeds = [self.id_to_idx[mid] for mid in liked_ids]
        seed_genres = set(g for pos in seeds for g in str(self.catalog.iloc[pos].genres).split("|"))
        result = []
        for pos in ranked:
            row = self.catalog.iloc[pos]
            movie = self._serialize_row(row)
            shared = sorted(seed_genres & set(str(row.genres).split("|")) - {"(no genres listed)"})
            reasons = []
            if shared:
                reasons.append("Shared genres: " + ", ".join(shared))
            if collaborative[pos] > 0 and weights[1] > 0:
                reasons.append("Liked by viewers who also liked your favourites")
            if not liked_ids:
                reasons.append("Popular in the recorded ratings dataset")
            if not reasons:
                reasons.append("Ranked using available content and audience signals")
            movie.update({"recommendation_score": round(float(scores[pos]), 6),
                          "explanation": "; ".join(reasons),
                          "components": {"content": float(content[pos]), "collaborative": float(collaborative[pos]),
                                         "popularity": float(self.hybrid.popularity[pos])}})
            result.append(movie)
        return {"movies": result, "weights": dict(zip(["content", "collaborative", "popularity"], weights)),
                "fallback": "popularity" if not liked_ids else ("content" if mode != "content" and weights[1] == 0 else None),
                "score_note": "Ranking scores are not probabilities or accuracy."}

    def fetch_external_metadata(self, movie_id: int) -> dict[str, Any]:
        """Return local catalog metadata or resolve missing fields via Wikipedia cache."""
        if movie_id in self.full_id_to_idx:
            row = self.full_catalog.iloc[self.full_id_to_idx[movie_id]]
            if str(row["poster_url"]) and str(row["overview"]):
                return {
                    "resolved": True,
                    "poster_url": str(row["poster_url"]),
                    "synopsis": str(row["overview"]),
                    "director": str(row["director"]),
                    "cast": str(row["cast"]),
                    "runtime": str(row["runtime"]),
                }

        key = str(movie_id)
        with self._lock:
            if key in self._meta_cache and self._meta_cache[key].get("resolved"):
                return self._meta_cache[key]

        if movie_id not in self.full_id_to_idx:
            return {}

        row = self.full_catalog.iloc[self.full_id_to_idx[movie_id]]
        title = str(row["display_title"])
        year = int(row["year"])
        meta: dict[str, Any] = {
            "resolved": True,
            "poster_url": str(row["poster_url"]) or None,
            "synopsis": str(row["overview"]) or "",
            "director": str(row["director"]) or "",
            "cast": str(row["cast"]) or "",
            "runtime": str(row["runtime"]) or "",
        }
        if not meta["synopsis"]:
            genres_text = ", ".join(
                g for g in str(row["genres"]).split("|") if g and g != "(no genres listed)"
            )
            meta["synopsis"] = (
                f"{title} ({year}) is a {genres_text or 'feature'} film "
                f"in the Matinee catalog."
            )
        with self._lock:
            self._meta_cache[key] = meta
            self._save_cache()
        return meta

    def get_movie_detail(self, movie_id: int) -> dict[str, Any] | None:
        """Return full film details + 'More like this' horizontal recommendations."""
        if movie_id not in self.id_to_idx:
            return None
        row = self.catalog.iloc[self.id_to_idx[movie_id]]
        base = self._serialize_row(row)
        ext = self.fetch_external_metadata(movie_id)
        base.update(
            {
                "poster_url": ext.get("poster_url") or base["poster_url"],
                "synopsis": ext.get("synopsis") or str(row["overview"]),
                "director": ext.get("director") or str(row["director"]),
                "cast": ext.get("cast") or str(row["cast"]),
                "runtime": ext.get("runtime") or str(row["runtime"]),
                "more_like_this": self.recommend_similar(movie_id, limit=8),
            }
        )
        return base

    def render_fallback_poster_svg(self, movie_id: int) -> str:
        """Generate an archival Criterion-style 2:3 SVG poster fallback."""
        if movie_id in self.full_id_to_idx:
            row = self.full_catalog.iloc[self.full_id_to_idx[movie_id]]
            title = str(row["display_title"])
            year = str(int(row["year"]))
            genre = str(row["primary_genre"]).upper()
        else:
            title, year, genre = "Untitled Film", "", "CINEMA"

        bg, ink, accent = PALETTES[movie_id % len(PALETTES)]
        words = title.split()
        lines: list[str] = []
        current = ""
        for word in words:
            if len(current) + len(word) + 1 <= 16:
                current = f"{current} {word}".strip()
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        lines = lines[:4]

        title_tspans = "".join(
            f'<tspan x="36" dy="{0 if idx == 0 else 36}">{html_lib.escape(line)}</tspan>'
            for idx, line in enumerate(lines)
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 600" width="400" height="600">
  <rect width="400" height="600" fill="{bg}"/>
  <rect x="20" y="20" width="360" height="560" fill="none" stroke="{ink}" stroke-opacity="0.18" stroke-width="1.5"/>
  <rect x="36" y="44" width="48" height="4" fill="{accent}"/>
  <text x="36" y="76" font-family="Inter, Helvetica, Arial, sans-serif" font-size="13" font-weight="600" letter-spacing="2.2" fill="{accent}">{html_lib.escape(genre)}</text>
  <text x="36" y="140" font-family="Georgia, 'Times New Roman', serif" font-size="30" font-weight="700" fill="{ink}">{title_tspans}</text>
  <circle cx="200" cy="400" r="68" fill="none" stroke="{accent}" stroke-opacity="0.32" stroke-width="1.5"/>
  <circle cx="200" cy="400" r="44" fill="{accent}" fill-opacity="0.12"/>
  <text x="36" y="544" font-family="Inter, Helvetica, Arial, sans-serif" font-size="15" font-weight="600" letter-spacing="1.5" fill="{ink}" fill-opacity="0.7">{html_lib.escape(year)}</text>
</svg>"""
