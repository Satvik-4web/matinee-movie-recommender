import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web_app

@pytest.fixture(scope='module')
def client():
    web_app.app.config['TESTING'] = True
    return web_app.app.test_client()

@pytest.mark.parametrize('url', ['/', '/static/app.js', '/static/styles.css', '/api/home', '/api/movies', '/api/movie/1', '/api/recommend/1', '/api/poster/1?fallback=1'])
def test_routes(client, url):
    assert client.get(url).status_code == 200

@pytest.mark.parametrize('endpoint', ['movies', 'search', 'recommend/1'])
@pytest.mark.parametrize('limit', ['abc', '-1', '0', '1.5', ''])
def test_invalid_limits(client, endpoint, limit):
    response = client.get(f'/api/{endpoint}?limit={limit}')
    assert response.status_code == 400
    assert 'error' in response.json

@pytest.mark.parametrize('endpoint,key,cap', [('movies','movies',48), ('search','results',15), ('recommend/1','movies',24)])
def test_limit_cap(client, endpoint, key, cap):
    assert len(client.get(f'/api/{endpoint}?limit=999999').json[key]) <= cap

def test_full_catalog_and_previously_excluded_title(client):
    service = web_app.get_service()
    assert len(service.catalog) == len(pd.read_csv(ROOT / 'data/movies_catalog.csv'))
    results = client.get('/api/search?q=Balto').json['results']
    assert any(m['title'] == 'Balto' for m in results)
    mid = next(m['id'] for m in results if m['title'] == 'Balto')
    assert client.get(f'/api/recommend/{mid}').status_code == 200

def test_recorded_ratings_only(client):
    catalog = web_app.get_service().catalog
    ratings = pd.read_csv(ROOT / 'data/ratings.csv')
    counts = ratings.groupby('movieId').rating.count()
    assert np.array_equal(catalog.rating_count.to_numpy(), catalog.movieId.map(counts).fillna(0).to_numpy())
    unrated = catalog[catalog.rating_count == 0].iloc[0]
    detail = client.get(f'/api/movie/{unrated.movieId}').json
    assert detail['rating'] is None
    assert detail['badge'] == 'Not rated'

def test_zero_similarity_not_inflated(client, monkeypatch):
    service = web_app.get_service()
    import movie_recommender.web_service as module
    monkeypatch.setattr(module, 'cosine_similarity', lambda *args: np.zeros((1, len(service.catalog))))
    recs = service.recommend_similar(1)
    assert all(m['match_pct'] == 0 for m in recs)
    assert all(m['id'] != 1 for m in recs)

def test_missing_film(client):
    assert client.get('/api/movie/999999999').status_code == 404
    assert client.get('/api/recommend/999999999').status_code == 404

def test_home_without_posters(client, monkeypatch):
    service = web_app.get_service()
    catalog = service.catalog.copy()
    catalog['poster_url'] = ''
    monkeypatch.setattr(service, 'catalog', catalog)
    assert service.home_showcase()['featured']['id']
