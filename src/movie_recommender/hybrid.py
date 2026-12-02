"""Explainable, sparse item-based collaborative + content recommendation."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity


class HybridRecommender:
    """Fit only on supplied ratings; callers control the training split."""
    def __init__(self, movie_ids, content_matrix, ratings):
        self.ids = np.asarray(movie_ids, dtype=int)
        self.positions = {int(mid): i for i, mid in enumerate(self.ids)}
        self.content = content_matrix
        ratings = ratings[ratings.movieId.isin(self.ids)].copy()
        if 'timestamp' in ratings:
            ratings = ratings.sort_values('timestamp')
        ratings = ratings.drop_duplicates(['userId', 'movieId'], keep='last')
        liked = ratings[ratings.rating >= 3.5]
        users = {uid: i for i, uid in enumerate(sorted(ratings.userId.unique()))}
        matrix = csr_matrix((np.ones(len(liked)),
                            ([self.positions[int(mid)] for mid in liked.movieId],
                             [users[uid] for uid in liked.userId])),
                            shape=(len(self.ids), len(users)), dtype=float)
        self.items = normalize(matrix, axis=1) if users else matrix
        self.counts = ratings.groupby('movieId').size().reindex(self.ids, fill_value=0).to_numpy()
        logs = np.log1p(self.counts)
        self.popularity = logs / max(float(logs.max()), 1.)

    def scores(self, liked_ids, mode='hybrid'):
        if mode not in {'hybrid', 'content', 'collaborative'}:
            raise ValueError('Unknown recommendation mode')
        positions = [self.positions[mid] for mid in dict.fromkeys(liked_ids) if mid in self.positions]
        content = np.zeros(len(self.ids))
        collaborative = np.zeros(len(self.ids))
        if positions:
            # Average seed similarities: multiple favourites contribute equally.
            content = cosine_similarity(self.content[positions], self.content).mean(axis=0)
            collaborative = (self.items[positions] @ self.items.T).toarray().mean(axis=0)
        unseen = np.ones(len(self.ids), dtype=bool)
        unseen[positions] = False
        supported = bool(np.any(collaborative[unseen] > 0))
        if not positions:
            weights = (0., 0., 1.)
        elif mode == 'content' or not supported:
            weights = (1., 0., 0.)
        elif mode == 'collaborative':
            weights = (0., 1., 0.)
        else:
            weights = (.45, .50, .05)
        total = weights[0]*content + weights[1]*collaborative + weights[2]*self.popularity
        return total, content, collaborative, weights
