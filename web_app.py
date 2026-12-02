"""Flask server for the minimalist editorial Movie Discovery web interface."""

from __future__ import annotations

import sys
import threading
from werkzeug.exceptions import BadRequest
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, render_template, request

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from movie_recommender.web_service import FilmDiscoveryService

app = Flask(
    __name__,
    template_folder=str(ROOT / "templates"),
    static_folder=str(ROOT / "static"),
)

_service: FilmDiscoveryService | None = None
_service_lock = threading.Lock()


def get_service() -> FilmDiscoveryService:
    global _service
    with _service_lock:
        if _service is None:
            _service = FilmDiscoveryService(data_dir=ROOT / "data")
    return _service


def parse_limit(default: int, maximum: int) -> int:
    try:
        value = int(request.args.get("limit", str(default)))
    except (TypeError, ValueError):
        raise BadRequest("limit must be a positive integer")
    if value < 1:
        raise BadRequest("limit must be a positive integer")
    return min(value, maximum)


@app.errorhandler(BadRequest)
def bad_request(error):
    return jsonify({"error": error.description}), 400


@app.route("/")
def index() -> str:
    service = get_service()
    return render_template(
        "index.html",
        industries=service.list_industries(),
        genres=service.list_genres(),
    )


@app.route("/api/home")
def api_home() -> Response:
    service = get_service()
    return jsonify(service.home_showcase())


@app.route("/api/movies")
def api_movies() -> Response:
    service = get_service()
    industry = request.args.get("industry", "All")
    genre = request.args.get("genre", "All")
    query = request.args.get("q", "")
    limit = parse_limit(16, 48)
    films = service.curated_grid(industry=industry, genre=genre, query=query, limit=limit)
    return jsonify({"movies": films})


@app.route("/api/search")
def api_search() -> Response:
    service = get_service()
    query = request.args.get("q", "")
    industry = request.args.get("industry", "All")
    limit = parse_limit(8, 15)
    matches = service.autocomplete(query=query, industry=industry, limit=limit)
    return jsonify({"results": matches})


@app.route("/api/recommend/<int:movie_id>")
def api_recommend(movie_id: int) -> Response:
    service = get_service()
    limit = parse_limit(16, 24)
    if movie_id not in service.id_to_idx:
        return jsonify({"error": "Film not found"}), 404
    seed_row = service.catalog.iloc[service.id_to_idx[movie_id]]
    seed = service._serialize_row(seed_row)
    recommendations = service.recommend_similar(movie_id, limit=limit)
    return jsonify({"seed": seed, "movies": recommendations})


@app.route("/api/movie/<int:movie_id>")
def api_movie_detail(movie_id: int) -> Response:
    service = get_service()
    detail = service.get_movie_detail(movie_id)
    if detail is None:
        return jsonify({"error": "Film not found"}), 404
    return jsonify(detail)


@app.route("/api/personalized", methods=["POST"])
def api_personalized():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("A JSON object is required")
    liked = body.get("liked_ids", [])
    if not isinstance(liked, list) or len(liked) > 20 or any(type(mid) is not int for mid in liked):
        raise BadRequest("liked_ids must contain at most 20 integer movie IDs")
    liked = list(dict.fromkeys(liked))
    service = get_service()
    if any(mid not in service.id_to_idx for mid in liked):
        raise BadRequest("Unknown movie ID in liked_ids")
    mode = body.get("mode", "hybrid")
    if mode not in ("hybrid", "content", "collaborative"):
        raise BadRequest("mode must be hybrid, content or collaborative")
    genre, industry = body.get("genre", "All"), body.get("industry", "All")
    if not isinstance(genre, str) or not isinstance(industry, str):
        raise BadRequest("Filters must be strings")
    return jsonify(service.personalized(liked, mode, parse_limit(12, 24), genre, industry))


@app.route("/api/poster/<int:movie_id>")
def api_poster(movie_id: int) -> Response:
    service = get_service()
    if request.args.get("fallback") != "1":
        meta = service.fetch_external_metadata(movie_id)
        poster_url = meta.get("poster_url")
        if poster_url:
            return redirect(poster_url, code=302)
    svg = service.render_fallback_poster_svg(movie_id)
    return Response(svg, mimetype="image/svg+xml")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8502, debug=False)
