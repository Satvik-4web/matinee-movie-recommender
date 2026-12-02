"""Reproducible chronological ranking and separate supervised evaluations."""
from __future__ import annotations
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from movie_recommender.web_service import FilmDiscoveryService
from movie_recommender.hybrid import HybridRecommender
from movie_recommender.preprocessing import clean_data, load_raw_data, prepare_dataset
from movie_recommender.regression import train_and_evaluate_regressors
from movie_recommender.classification import train_and_evaluate_classifiers
from sklearn.metrics.pairwise import cosine_similarity


def ranking_metrics(recommended, relevant, k=10):
    """Binary relevance; fixed-k precision, recall, NDCG and hit rate."""
    if not relevant:
        raise ValueError('At least one relevant item is required')
    hits = np.array([int(mid in relevant) for mid in recommended[:k]], dtype=float)
    dcg = float(np.sum(hits / np.log2(np.arange(len(hits)) + 2)))
    ideal = float(np.sum(1 / np.log2(np.arange(min(k, len(relevant))) + 2)))
    return {'precision': float(hits.sum() / k), 'recall': float(hits.sum() / len(relevant)),
            'ndcg': dcg / ideal, 'hit_rate': float(hits.sum() > 0)}


def temporal_split(ratings, fraction=0.8):
    """One global timestamp boundary; tied timestamps always stay together."""
    ordered = ratings.sort_values(['timestamp', 'userId', 'movieId'])
    cutoff = int(ordered.iloc[int(len(ordered) * fraction)]['timestamp'])
    return ordered[ordered.timestamp < cutoff].copy(), ordered[ordered.timestamp >= cutoff].copy(), cutoff


def bootstrap_interval(values, rng):
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate_ranking(data_dir, output, k=10, seed=42):
    service = FilmDiscoveryService(data_dir)
    _, ratings = clean_data(*load_raw_data(data_dir))
    train, test, cutoff = temporal_split(ratings)
    ids = service.catalog.movieId.to_numpy(dtype=int)
    positions = service.id_to_idx
    known = set(ids)
    stats = train.groupby('movieId').rating.agg(['mean', 'count'])
    # Never use full-dataset cached ratings for evaluation's popularity or rating bonus.
    means = pd.Series(ids).map(stats['mean']).fillna(0).to_numpy()
    counts = pd.Series(ids).map(stats['count']).fillna(0).to_numpy()
    hybrid = HybridRecommender(ids, service.tfidf_matrix, train)
    train_groups = {int(uid): group for uid, group in train.groupby('userId')}
    rng = np.random.default_rng(seed)
    rows, examples = [], []
    recommended_sets = {name: set() for name in ['Popularity', 'TF-IDF cosine', 'Matinee ranking', 'Profile content', 'Collaborative', 'Hybrid', 'Random']}
    candidates_union = set()
    queries = []
    for uid, future in test.groupby('userId'):
        history = train_groups.get(int(uid))
        if history is None or len(history) < 5:
            continue
        liked = history[(history.rating >= 3.5) & history.movieId.isin(known)]
        relevant = set(future.loc[future.rating >= 3.5, 'movieId']) & known
        seen = set(history.movieId)
        relevant -= seen
        if liked.empty or not relevant:
            continue
        chosen = liked.sort_values(['timestamp', 'movieId']).iloc[-1]
        queries.append((int(uid), int(chosen.movieId), seen, relevant))
    if not queries:
        raise ValueError('No eligible evaluation queries')
    for uid, movie_id, seen, relevant in queries:
        pos = positions[movie_id]
        sims = cosine_similarity(service.tfidf_matrix[pos], service.tfidf_matrix).ravel()
        industry = service.industry_arr[pos]
        bonus = np.where((service.industry_arr == industry) & (service.industry_arr != 'Global'), .14, 0.)
        scores = {'Popularity': counts, 'TF-IDF cosine': sims,
                  'Matinee ranking': sims + bonus + .03 * means / 5., 'Random': rng.random(len(ids))}
        history = train_groups[uid]
        liked_ids = history[(history.rating >= 3.5) & history.movieId.isin(known)].sort_values(['timestamp', 'movieId']).tail(20).movieId.tolist()
        scores['Profile content'] = hybrid.scores(liked_ids, 'content')[0]
        scores['Collaborative'] = hybrid.scores(liked_ids, 'collaborative')[0]
        scores['Hybrid'] = hybrid.scores(liked_ids, 'hybrid')[0]
        mask = ~np.isin(ids, list(seen))
        candidate_ids = ids[mask]
        candidates_union.update(candidate_ids.tolist())
        for name, score in scores.items():
            # Fixed movie-ID tie break shared across methods.
            recs = candidate_ids[np.lexsort((candidate_ids, -score[mask]))[:k]].tolist()
            recommended_sets[name].update(recs)
            metrics = ranking_metrics(recs, relevant, k)
            rows.append({'user_id': uid, 'seed_movie_id': movie_id, 'model': name,
                         'relevant_count': len(relevant), **metrics})
            if len(examples) < 12 and name == 'Matinee ranking':
                examples.append({'user_id': uid, 'seed': str(service.catalog.iloc[pos].display_title),
                                 'recommendations': [{'title': str(service.catalog.iloc[positions[mid]].display_title),
                                                      'held_out_like': mid in relevant} for mid in recs]})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'ranking_per_user.csv', index=False)
    summary = []
    ci_rng = np.random.default_rng(seed)
    for name, group in frame.groupby('model', sort=False):
        row = {'model': name, 'users': len(group)}
        for metric in ['precision','recall','ndcg','hit_rate']:
            row[metric + f'@{k}'] = float(group[metric].mean())
            row[metric + '_95ci'] = bootstrap_interval(group[metric], ci_rng)
        row['catalog_coverage'] = len(recommended_sets[name]) / len(candidates_union)
        summary.append(row)
    pd.DataFrame([{key:value for key,value in r.items() if not key.endswith('95ci')} for r in summary]).to_csv(output / 'ranking_summary.csv',index=False)
    protocol = {'seed':seed,'k':k,'catalog_size':len(ids),'train_ratings':len(train),'test_ratings':len(test),
                'cutoff_unix':cutoff,'cutoff_utc':str(pd.to_datetime(cutoff,unit='s',utc=True)),
                'eligible_users':len(queries),'test_users_total':int(test.userId.nunique()),
                'split':'Global chronological 80% boundary, ties in test; no test ratings in ranking statistics.',
                'query':'Single-seed methods use latest training like; profile methods use latest up to 20 training likes. Same eligible users, seen exclusions and candidates.',
                'candidate_set':'All catalog movies except training-seen films, no sampled negatives.',
                'relevance':'Held-out rating >=3.5; unobserved movies count as non-relevant, not proven dislikes.',
                'metadata':'Transductive static catalog: present-day metadata available for all catalog entries, not a historical replay.',
                'uncertainty':'2000 user-level bootstrap resamples, 95% intervals; same query users for every model.'}
    payload={'protocol':protocol,'results':summary,'examples':examples}
    (output/'ranking_results.json').write_text(json.dumps(payload,indent=2))
    return payload


def evaluate_supervised(data_dir, output, seed):
    dataset=prepare_dataset(data_dir=data_dir,random_state=seed)
    _, regressors=train_and_evaluate_regressors(dataset.X_train,dataset.y_train_reg,dataset.X_test,dataset.y_test_reg,dataset.feature_names,random_state=seed)
    _, classifiers=train_and_evaluate_classifiers(dataset.X_train,dataset.y_train_clf,dataset.X_test,dataset.y_test_clf,random_state=seed)
    reg=pd.DataFrame([asdict(r) for r in regressors]); clf=pd.DataFrame([asdict(r) for r in classifiers])
    reg.to_csv(output/'regression_metrics.csv',index=False);clf.to_csv(output/'classification_metrics.csv',index=False)
    return reg,clf


def make_report(payload, output, reg=None, clf=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k=payload['protocol']['k'];results=payload['results']
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,metric in zip(axes,['precision','recall','ndcg']):
        vals=np.array([r[f'{metric}@{k}'] for r in results])
        intervals=np.array([r[f'{metric}_95ci'] for r in results])
        ax.bar(range(len(results)),vals,color=['#697889','#319c97','#3154a4','#c9b997'])
        ax.errorbar(range(len(results)),vals,yerr=np.maximum(0,np.stack([vals-intervals[:,0],intervals[:,1]-vals])),fmt='none',color='black',capsize=3)
        ax.set_xticks(range(len(results)),[r['model'] for r in results],rotation=25,ha='right')
        ax.set_title(f'{metric.title()}@{k}');ax.set_ylim(bottom=0)
    fig.suptitle(f"Movie recommendation evaluation — {payload['protocol']['eligible_users']} users; 95% bootstrap intervals")
    fig.tight_layout();fig.savefig(output/'ranking_comparison.png',dpi=180);plt.close(fig)
    p=payload['protocol']
    lines=['# Matinee: measured evaluation','', '## Recommendation ranking', '',
           f"Global chronological split: {p['train_ratings']:,} training ratings and {p['test_ratings']:,} test ratings. Cutoff: {p['cutoff_utc']}. Eligible users: {p['eligible_users']} of {p['test_users_total']} with test interactions.", '',
           '| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Catalog coverage |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in results:lines.append('| '+r['model']+' | '+' | '.join(f"{r[key]:.4f}" for key in [f'precision@{k}',f'recall@{k}',f'ndcg@{k}',f'hit_rate@{k}','catalog_coverage'])+' |')
    mat=next(r for r in results if r['model']=='Hybrid');pop=next(r for r in results if r['model']=='Popularity')
    lines+=['',f"Hybrid minus popularity NDCG@{k}: {mat[f'ndcg@{k}']-pop[f'ndcg@{k}']:+.4f}. These are measured results, not a claim that the hybrid model beats the baseline.",'',
            '![Ranking comparison](ranking_comparison.png)','', '## How to interpret this', '',
            '- Precision@10: fraction of ten returned films that are held-out likes.',
            '- Recall@10: fraction of a user’s held-out likes recovered in those ten films.',
            '- NDCG@10: rewards placing held-out likes nearer the top (binary relevance).',
            '- Hit rate@10: fraction of users receiving at least one held-out liked film.',
            '- Coverage: distinct recommended films divided by the union of eligible candidate films.',
            '- Only a small cohort qualifies in this dataset (25 users in the bundled run). Treat these as preliminary results, not broad quality claims.',
            '- Per-user CSV and JSON include reproducible metrics and bootstrap intervals. Intervals are descriptive; no significance test is claimed.', '',
            '## Protocol and limitations','',
            '- Single-seed methods use the latest training like; profile content, collaborative and hybrid use up to 20 recent training likes. Compare profile content and collaborative with hybrid as component ablations; single-seed methods receive less preference information.',
            '- At least five training interactions, one training like, and one unseen held-out like are required. Users failing this criterion are excluded.',
            '- All catalog films compete; only training-seen films are removed. There is no easy sampled-negative candidate set.',
            '- Popularity counts and Matinee rating bonuses are recomputed from training data only. Static text features contain no held-out rating statistics.',
            '- Full present-day catalog metadata is available at training time (transductive evaluation), including films with no training interactions. This is not a historical deployment simulation.',
            '- Missing ratings are treated as non-relevance, although users may like those films. Sparse historical ratings and weak metadata limit this benchmark.',
            '- No click-through, live-user satisfaction, or regional-language quality claims are supported by these offline metrics.','']
    if reg is not None:
        lines+=['## Separate supervised ML laboratory','', 'These models are not used by the website. They use the existing random stratified 80/20 split after active-user/movie filtering, not the chronological ranking split above. User/movie aggregates and scalers use only the training split. Training rows use five-fold out-of-fold target aggregates; test rows use full-training aggregates. No row uses its own target to build its training features. Active-user/movie filtering is based on the full interaction table, so this remains an exploratory warm-start benchmark.','', '| Regressor | RMSE | MAE | R² |','| --- | ---: | ---: | ---: |']
        for _,r in reg.iterrows():lines.append(f"| {r.model_name} | {r.rmse:.4f} | {r.mae:.4f} | {r.r2:.4f} |")
        lines+=['','| Classifier | Accuracy | Precision | Recall | F1 |','| --- | ---: | ---: | ---: | ---: |']
        for _,r in clf.iterrows():lines.append(f"| {r.model_name} | {r.accuracy:.4f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} |")
    lines+=['','## Reproduce','','```bash','python evaluate.py','python -m pytest -q','```','','Use `python evaluate.py --ranking-only` to skip supervised training. Outputs are written to `evaluation_results/`. Fixed random seed: 42. Dependencies and versions are recorded in `environment.json`.']
    (output/'Evaluation-Report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'evaluation_results')
    parser.add_argument('--ranking-only',action='store_true')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    import sklearn, scipy, platform
    (args.output_dir/'environment.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'scipy':scipy.__version__},indent=2))
    payload=evaluate_ranking(args.data_dir,args.output_dir)
    print(pd.read_csv(args.output_dir/'ranking_summary.csv').to_string(index=False),flush=True)
    reg=clf=None
    if not args.ranking_only:reg,clf=evaluate_supervised(args.data_dir,args.output_dir,42)
    make_report(payload,args.output_dir,reg,clf)
    print('Saved evaluation results to',args.output_dir)

if __name__=='__main__':main()
