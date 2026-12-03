import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import web_app
from movie_recommender.hybrid import HybridRecommender

@pytest.fixture(scope='module')
def client():
    return web_app.app.test_client()

@pytest.mark.parametrize('body', [None, [], {'liked_ids': '1'}, {'liked_ids': [True]}, {'liked_ids': [999999999]}, {'liked_ids': [1]*21}, {'mode': []}, {'genre': []}])
def test_invalid_profile(client, body):
    assert client.post('/api/personalized', json=body).status_code == 400

@pytest.mark.parametrize('mode', ['hybrid','content','collaborative'])
def test_profile_excludes_seeds_and_explains(client, mode):
    response = client.post('/api/personalized?limit=5', json={'liked_ids':[1,2,1],'mode':mode})
    assert response.status_code == 200
    result = response.json
    assert len(result['movies']) == 5
    assert not {1,2} & {movie['id'] for movie in result['movies']}
    for movie in result['movies']:
        assert movie['explanation']
        assert all(np.isfinite(value) for value in movie['components'].values())
        c=movie['components']; w=result['weights']
        assert movie['recommendation_score'] == pytest.approx(sum(c[k]*w[k] for k in w), abs=1e-6)

def test_empty_profile_and_genre(client):
    result=client.post('/api/personalized',json={'liked_ids':[], 'genre':'Comedy'}).json
    assert result['fallback']=='popularity'
    assert all('Comedy' in movie['genres'] for movie in result['movies'])

def test_known_collaborative_cosine_and_cold_item():
    ratings=pd.DataFrame({'userId':[1,2,1], 'movieId':[10,10,20], 'rating':[5.,4.,5.]})
    model=HybridRecommender([10,20,30],csr_matrix(np.eye(3)),ratings)
    _,_,cf,_=model.scores([10])
    assert cf[1] == pytest.approx(1/np.sqrt(2))
    assert cf[2] == 0
    assert model.scores([30])[3] == (1.,0.,0.)
    assert model.scores([])[3] == (0.,0.,1.)

def test_training_only_ratings_change_model():
    train=pd.DataFrame({'userId':[1,1], 'movieId':[10,20], 'rating':[5.,1.]})
    model=HybridRecommender([10,20],csr_matrix(np.eye(2)),train)
    assert model.scores([10])[2][1] == 0
    future=pd.DataFrame({'userId':[2,2], 'movieId':[10,20], 'rating':[5.,5.]})
    all_data=HybridRecommender([10,20],csr_matrix(np.eye(2)),pd.concat([train,future]))
    assert all_data.scores([10])[2][1] > 0

def test_modes_differ_with_audience_data(client):
    results = {mode:client.post('/api/personalized', json={'liked_ids':[1], 'mode':mode}).json for mode in ['content','collaborative','hybrid']}
    rankings = {mode:tuple(m['id'] for m in data['movies']) for mode,data in results.items()}
    assert len(set(rankings.values())) == 3
    assert all(data['fallback'] is None for data in results.values())

def test_carry_on_jatta_fallback_is_honest(client):
    service = web_app.get_service()
    movie = service.catalog[service.catalog.display_title.str.lower() == 'carry on jatta'].iloc[0]
    assert movie.rating_count == 0
    content = client.post('/api/personalized', json={'liked_ids':[int(movie.movieId)], 'mode':'content'}).json
    for mode in ['collaborative','hybrid']:
        result = client.post('/api/personalized', json={'liked_ids':[int(movie.movieId)], 'mode':mode}).json
        assert result['fallback'] == 'content'
        assert result['weights'] == {'content':1., 'collaborative':0., 'popularity':0.}
        assert [m['id'] for m in result['movies']] == [m['id'] for m in content['movies']]
