"""Evaluation and topic-quality utilities for the PDM music recommender."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Sequence

import torch
from tqdm import tqdm


def calculate_cr(
    recommendations_for_all_users: Sequence[Sequence[int]],
    candidate_items_of_all_users: Sequence[Sequence[int]],
) -> float:
    """Calculate cumulative recall for top-N recommendations.

    The first item in each candidate list is treated as the held-out positive item.
    """
    hits = [
        int(candidate_data[0] in recommended_items)
        for recommended_items, candidate_data in zip(
            recommendations_for_all_users,
            candidate_items_of_all_users,
        )
    ]
    return sum(hits) / len(hits) if hits else 0.0


def calculate_ndcg(
    recommendations_for_all_users: Sequence[Sequence[int]],
    candidate_items_of_all_users: Sequence[Sequence[int]],
) -> float:
    """Calculate normalized discounted cumulative gain for top-N recommendations."""
    scores = []
    for recommended_items, candidate_data in zip(
        recommendations_for_all_users,
        candidate_items_of_all_users,
    ):
        positive_item = candidate_data[0]
        if positive_item in recommended_items:
            scores.append(1.0 / math.log2(recommended_items.index(positive_item) + 2))
        else:
            scores.append(0.0)

    return sum(scores) / len(scores) if scores else 0.0


def recommend_n(
    item_probability_matrix: torch.Tensor,
    candidate_list_of_all_users: Sequence[Sequence[int]],
    top_n: int,
) -> list[list[int]]:
    """Recommend the top-N candidate items for every user."""
    recommendations = []

    for user_id, candidate_list in enumerate(candidate_list_of_all_users):
        candidate_probabilities = item_probability_matrix[user_id, candidate_list]
        _, top_indices = torch.topk(candidate_probabilities, min(top_n, len(candidate_list)))
        recommendations.append([candidate_list[index] for index in top_indices.tolist()])

    return recommendations


def calculate_popularity(
    track_count_list: Sequence[int] | torch.Tensor,
    top_1_recommend_list: Sequence[int],
) -> float:
    """Calculate the mean popularity of the top-1 recommended tracks."""
    if not top_1_recommend_list:
        return 0.0

    track_counts = torch.as_tensor(track_count_list, dtype=torch.float32)
    recommended_items = torch.as_tensor(top_1_recommend_list, dtype=torch.long)
    return torch.mean(track_counts[recommended_items]).item()


def calculate_gini(user_events_list: Sequence[Sequence[int]]) -> list[float]:
    """Calculate a normalized user-level listening concentration score."""
    user_gini_indices = []

    for listened_tracks in user_events_list:
        if not listened_tracks:
            user_gini_indices.append(0.0)
            continue

        counts = list(Counter(listened_tracks).values())
        mean_count = sum(counts) / len(counts)

        if mean_count == 0 or len(counts) == 1:
            user_gini_indices.append(0.0)
            continue

        pairwise_difference = 0.0
        for i in range(len(counts) - 1):
            for j in range(i + 1, len(counts)):
                pairwise_difference += abs(counts[i] - counts[j])

        user_gini_indices.append(pairwise_difference / (len(counts) * mean_count))

    h_index = torch.log2(1 / (torch.tensor(user_gini_indices, dtype=torch.float32) + 1))
    denominator = torch.sum(h_index)

    if denominator == 0:
        return [0.0 for _ in user_gini_indices]

    return (h_index / denominator).tolist()


def calculate_popular_track_ratio(
    track_count_list: Sequence[int],
    user_events_list: Sequence[Sequence[int]],
    popularity_quantile: float = 0.2,
) -> list[float]:
    """Calculate the ratio of popular tracks in each user's listening history."""
    if not track_count_list:
        return [0.0 for _ in user_events_list]

    num_popular_tracks = max(1, int(len(track_count_list) * popularity_quantile))
    sorted_track_counts = sorted(track_count_list, reverse=True)
    popular_threshold = sorted_track_counts[num_popular_tracks - 1]
    popular_tracks = {
        track for track, count in enumerate(track_count_list) if count >= popular_threshold
    }

    user_ratios = []
    for listened_tracks in user_events_list:
        if not listened_tracks:
            user_ratios.append(0.0)
        else:
            popular_count = sum(1 for track in listened_tracks if track in popular_tracks)
            user_ratios.append(popular_count / len(listened_tracks))

    return user_ratios


def calculate_topic_diversity(
    topic_word_distribution: torch.Tensor,
    top_n: int = 50,
) -> tuple[torch.Tensor, float, float]:
    """Calculate topic uniqueness based on each topic's top-N words/items."""
    num_topics, _ = topic_word_distribution.size()
    top_n = min(top_n, topic_word_distribution.size(1))
    _, indices = torch.topk(topic_word_distribution, top_n, dim=1)

    uniqueness_scores = []
    for topic_idx in range(num_topics):
        top_indices = indices[topic_idx]
        is_unique = torch.ones(top_n, dtype=torch.bool, device=topic_word_distribution.device)

        for other_topic_idx in range(num_topics):
            if other_topic_idx != topic_idx:
                is_unique &= ~top_indices.unsqueeze(1).eq(indices[other_topic_idx]).any(dim=1)

        uniqueness_scores.append(is_unique.sum().float() / top_n)

    topic_diversity = torch.stack(uniqueness_scores)
    return topic_diversity, torch.mean(topic_diversity).item(), torch.var(topic_diversity).item()


def _intersection_size(list1: Sequence[int], list2: Sequence[int], depth: int) -> int:
    return len(set(list1[:depth]).intersection(list2[:depth]))


def _rbo(list1: Sequence[int], list2: Sequence[int], p: float = 0.9) -> float:
    depth = min(len(list1), len(list2))
    overlap = sum(
        (_intersection_size(list1, list2, d) / d) * (p ** (d - 1))
        for d in range(1, depth + 1)
    )
    return (1 - p) * overlap


def calculate_rbo_mean(
    topic_word_distribution: torch.Tensor,
    p: float = 0.9,
    top_n: int = 50,
) -> torch.Tensor:
    """Calculate the mean rank-biased overlap among topic top-word lists."""
    num_topics, num_words = topic_word_distribution.shape
    top_n = min(top_n, num_words)
    _, top_indices = torch.topk(topic_word_distribution, top_n, dim=1)
    top_indices = top_indices.cpu().tolist()

    if num_topics <= 1:
        return torch.tensor(0.0)

    rbo_matrix = torch.zeros(num_topics, num_topics)

    for i in range(num_topics):
        for j in range(i + 1, num_topics):
            rbo_score = _rbo(top_indices[i], top_indices[j], p)
            rbo_matrix[i, j] = rbo_score
            rbo_matrix[j, i] = rbo_score

    return torch.mean(torch.sum(rbo_matrix, dim=1) / (num_topics - 1))


def _all_integer_pairs(integer_list: Sequence[int]) -> list[tuple[int, int]]:
    return list(itertools.combinations(integer_list, 2))


def _compute_pmi(track_x: int, track_y: int, event_sets: Sequence[set[int]]) -> torch.Tensor:
    total_users = len(event_sets)
    if total_users == 0:
        return torch.tensor(0.0)

    count_x = sum(track_x in events for events in event_sets)
    count_y = sum(track_y in events for events in event_sets)
    count_xy = sum(track_x in events and track_y in events for events in event_sets)

    p_x = count_x / total_users
    p_y = count_y / total_users
    p_xy = count_xy / total_users

    if p_xy == 0 or p_x == 0 or p_y == 0:
        return torch.tensor(0.0)

    return torch.log(torch.tensor(p_xy / (p_x * p_y)))


def calculate_pmi_mean(
    topic_word_distribution: torch.Tensor,
    user_events_list: Sequence[Sequence[int]],
    top_n: int,
) -> torch.Tensor:
    """Calculate the average PMI of representative tracks for every topic."""
    top_n = min(top_n, topic_word_distribution.size(1))
    top_k_indices = torch.topk(topic_word_distribution, top_n, dim=1).indices.cpu().tolist()
    event_sets = [set(events) for events in user_events_list]

    topic_pmi_scores = torch.zeros(len(topic_word_distribution), device=topic_word_distribution.device)

    for topic_idx in tqdm(range(len(topic_word_distribution)), desc="Calculating PMI"):
        for track_x, track_y in _all_integer_pairs(top_k_indices[topic_idx]):
            topic_pmi_scores[topic_idx] += _compute_pmi(track_x, track_y, event_sets).to(
                topic_word_distribution.device,
            )

    if top_n > 1:
        topic_pmi_scores /= (top_n * (top_n - 1)) / 2

    return topic_pmi_scores


# Backward-compatible aliases used by the original notebook.
calculate_CR = calculate_cr
calculate_NDCG = calculate_ndcg
recommend_N = recommend_n
calculate_Gini = calculate_gini
