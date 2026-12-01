"""Association Rules Learning from the syllabus:
- Basic concepts: Support, Confidence, Lift
- Naive frequent itemset algorithm
- Apriori algorithm (candidate generation + anti-monotone pruning)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import pandas as pd


@dataclass(frozen=True)
class AssociationRule:
    """Association rule Antecedent => Consequent with Support, Confidence, and Lift."""

    antecedent: tuple[int, ...]
    consequent: tuple[int, ...]
    antecedent_titles: tuple[str, ...]
    consequent_titles: tuple[str, ...]
    support: float
    confidence: float
    lift: float


def build_liked_baskets(
    ratings: pd.DataFrame,
    min_rating: float = 4.0,
    min_movie_ratings: int = 50,
) -> list[frozenset[int]]:
    """Build per-user baskets of liked popular movies."""
    counts = ratings.groupby("movieId")["rating"].count()
    popular_ids = set(counts[counts > min_movie_ratings].index.tolist())

    liked = ratings[(ratings["rating"] >= min_rating) & (ratings["movieId"].isin(popular_ids))]
    baskets = [
        frozenset(group["movieId"].astype(int).tolist())
        for _, group in liked.groupby("userId")
        if len(group) >= 2
    ]
    return baskets


def naive_frequent_itemsets(
    baskets: list[frozenset[int]],
    min_support: float = 0.1,
    max_length: int = 2,
    max_items: int = 30,
) -> dict[frozenset[int], float]:
    """Naive brute-force enumeration of combinations up to max_length."""
    if not baskets:
        return {}
    n_baskets = len(baskets)
    item_counts: dict[int, int] = {}
    for basket in baskets:
        for item in basket:
            item_counts[item] = item_counts.get(item, 0) + 1

    # Cap item universe for naive brute-force demonstration to avoid combinatorial explosion
    top_items = sorted(item_counts, key=item_counts.get, reverse=True)[:max_items]
    frequent: dict[frozenset[int], float] = {}

    for length in range(1, max_length + 1):
        for comb in combinations(top_items, length):
            itemset = frozenset(comb)
            support = sum(1 for b in baskets if itemset.issubset(b)) / n_baskets
            if support >= min_support:
                frequent[itemset] = support
    return frequent


def apriori_frequent_itemsets(
    baskets: list[frozenset[int]],
    min_support: float = 0.08,
    max_length: int = 3,
) -> dict[frozenset[int], float]:
    """Apriori algorithm using level-wise candidate generation and subset pruning."""
    if not baskets:
        return {}

    n_baskets = len(baskets)
    item_counts: dict[int, int] = {}
    for basket in baskets:
        for item in basket:
            item_counts[item] = item_counts.get(item, 0) + 1

    current_level: dict[frozenset[int], float] = {
        frozenset([item]): count / n_baskets
        for item, count in item_counts.items()
        if (count / n_baskets) >= min_support
    }
    all_frequent: dict[frozenset[int], float] = dict(current_level)

    k = 2
    while current_level and k <= max_length:
        prev_sets = sorted(current_level.keys(), key=lambda s: sorted(s))
        candidates: set[frozenset[int]] = set()
        for i in range(len(prev_sets)):
            for j in range(i + 1, len(prev_sets)):
                union = prev_sets[i] | prev_sets[j]
                if len(union) != k:
                    continue
                # Anti-monotone pruning: every (k-1)-subset must be frequent
                if all(frozenset(sub) in current_level for sub in combinations(union, k - 1)):
                    candidates.add(union)

        next_level: dict[frozenset[int], float] = {}
        for cand in candidates:
            support = sum(1 for b in baskets if cand.issubset(b)) / n_baskets
            if support >= min_support:
                next_level[cand] = support

        all_frequent.update(next_level)
        current_level = next_level
        k += 1

    return all_frequent


def generate_association_rules(
    frequent_itemsets: dict[frozenset[int], float],
    movies: pd.DataFrame,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
) -> list[AssociationRule]:
    """Generate association rules A => B from Apriori frequent itemsets."""
    title_map = dict(zip(movies["movieId"].astype(int), movies["title"].astype(str)))
    rules: list[AssociationRule] = []

    for itemset, sup_ab in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for ant_len in range(1, len(items)):
            for ant_tuple in combinations(items, ant_len):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = frequent_itemsets.get(ant)
                sup_b = frequent_itemsets.get(cons)
                if not sup_a or not sup_b:
                    continue

                confidence = sup_ab / sup_a
                lift = confidence / sup_b
                if confidence >= min_confidence and lift >= min_lift:
                    ant_sorted = tuple(sorted(ant))
                    cons_sorted = tuple(sorted(cons))
                    rules.append(
                        AssociationRule(
                            antecedent=ant_sorted,
                            consequent=cons_sorted,
                            antecedent_titles=tuple(
                                title_map.get(mid, f"Movie {mid}") for mid in ant_sorted
                            ),
                            consequent_titles=tuple(
                                title_map.get(mid, f"Movie {mid}") for mid in cons_sorted
                            ),
                            support=float(sup_ab),
                            confidence=float(confidence),
                            lift=float(lift),
                        )
                    )

    rules.sort(key=lambda r: (r.confidence, r.lift, r.support), reverse=True)
    return rules


def recommend_from_rules(
    rules: list[AssociationRule],
    liked_movie_ids: set[int],
    n: int = 10,
) -> list[dict[str, object]]:
    """Recommend unseen movies triggered by matching Apriori association rules."""
    best_by_movie: dict[int, dict[str, object]] = {}

    for rule in rules:
        if set(rule.antecedent).issubset(liked_movie_ids):
            for mid, title in zip(rule.consequent, rule.consequent_titles):
                if mid in liked_movie_ids:
                    continue
                cand = {
                    "movieId": mid,
                    "title": title,
                    "confidence": rule.confidence,
                    "lift": rule.lift,
                    "support": rule.support,
                    "triggered_by": ", ".join(rule.antecedent_titles),
                }
                existing = best_by_movie.get(mid)
                if existing is None or (cand["confidence"], cand["lift"]) > (
                    existing["confidence"],
                    existing["lift"],
                ):
                    best_by_movie[mid] = cand

    ranked = sorted(
        best_by_movie.values(),
        key=lambda row: (float(row["confidence"]), float(row["lift"])),
        reverse=True,
    )
    return ranked[:n]
