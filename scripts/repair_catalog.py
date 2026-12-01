"""Reconcile bundled ratings and conservative language labels without network calls."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def repair(data_dir=ROOT / 'data'):
    data_dir = Path(data_dir)
    catalog = pd.read_csv(data_dir / 'movies_catalog.csv')
    ratings = pd.read_csv(data_dir / 'ratings.csv')
    movies = pd.read_csv(data_dir / 'movies.csv')
    # These two bundled records describe the same 2001 film. Preserve rated ID.
    lagaan = catalog[(catalog.display_title.str.startswith('Lagaan')) & (catalog.year == 2001)]
    if len(lagaan) == 2:
        counts = ratings.movieId.value_counts()
        keep = max(lagaan.movieId, key=lambda mid: counts.get(mid, 0))
        drop = next(mid for mid in lagaan.movieId if mid != keep)
        richer = lagaan.loc[lagaan.overview.fillna('').str.len().idxmax()]
        for col in ['overview', 'director', 'cast', 'runtime', 'poster_url']:
            catalog.loc[catalog.movieId == keep, col] = richer[col]
        catalog.loc[catalog.movieId == keep, ['industry', 'language']] = ['Bollywood', 'hi']
        catalog = catalog[catalog.movieId != drop].copy()
        movies = movies[movies.movieId != drop]
        ratings['movieId'] = ratings.movieId.replace({drop: keep})
        ratings = ratings.sort_values('timestamp').drop_duplicates(['userId', 'movieId'], keep='last')
    # Original dataset does not supply language. Do not assume every film is English.
    uncertain = catalog.industry.eq('Hollywood')
    catalog.loc[uncertain, ['industry', 'language']] = ['Global', 'und']
    for title, language in [('Spirited Away', 'ja'), ('Seven Samurai', 'ja'), ('Amelie', 'fr')]:
        catalog.loc[catalog.display_title.str.startswith(title), ['industry', 'language']] = ['Global', language]
    stats = ratings.groupby('movieId').rating.agg(['mean', 'count'])
    catalog['rating'] = catalog.movieId.map(stats['mean']).round(1)
    catalog['rating_count'] = catalog.movieId.map(stats['count']).fillna(0).astype(int)
    catalog = catalog.drop(columns=['tags'], errors='ignore')
    catalog.to_csv(data_dir / 'movies_catalog.csv', index=False)
    movies.to_csv(data_dir / 'movies.csv', index=False)
    ratings.to_csv(data_dir / 'ratings.csv', index=False)
    print(f'Reconciled {len(catalog)} movies; {sum(catalog.rating_count == 0)} have no recorded ratings.')

if __name__ == '__main__':
    repair()
