"""Command-line entry point for training and evaluating PDM on prepared 30Music data."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd

from pdm import ProbabilisticDisentangledModel


def _literal_list(value: str) -> list[int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a list literal, got: {value!r}")
    return parsed


def load_prepared_data(data_dir: Path):
    """Load the preprocessed CSV files expected by the original notebook."""
    track_count_df = pd.read_csv(data_dir / "track_count.csv")
    user_events_df = pd.read_csv(data_dir / "topic_model_train.csv")
    candidate_df = pd.read_csv(data_dir / "predict_performance_test.csv")

    user_events = [_literal_list(value) for value in user_events_df["train_set"]]
    user_intensity_labels = user_events_df["listen_count_intensity"].astype(int).tolist()
    candidate_items = [_literal_list(value) for value in candidate_df["test_set"]]

    track_play_counts = track_count_df["playcount"].tolist()
    track_user_counts = track_count_df["user_count"].tolist()
    num_tracks = int(track_count_df["serial_number"].max()) + 1

    return track_play_counts, track_user_counts, user_events, user_intensity_labels, candidate_items, num_tracks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the PDM recommender.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing prepared CSV files.")
    parser.add_argument("--topics", type=int, default=50, help="Number of latent interest topics.")
    parser.add_argument("--iterations", type=int, default=20, help="Number of outer variational iterations.")
    parser.add_argument("--inner-iterations", type=int, default=50, help="Number of inner coordinate updates per outer iteration.")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations per user.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default=None, help="Torch device, for example 'cpu', 'cuda', or 'cuda:0'.")
    parser.add_argument("--mu-batch-size", type=int, default=2000, help="Batch size for mu updates.")
    parser.add_argument("--sigma-batch-size", type=int, default=2000, help="Batch size for sigma updates.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    (
        track_play_counts,
        track_user_counts,
        user_events,
        user_intensity_labels,
        candidate_items,
        num_tracks,
    ) = load_prepared_data(args.data_dir)

    alpha = 50 / args.topics
    model = ProbabilisticDisentangledModel(
        num_topics=args.topics,
        alpha=alpha,
        beta=0.01,
        gamma=[1.0, 5.0],
        zeta=0.001,
        delta=1.0,
        track_play_counts=track_play_counts,
        num_tracks=num_tracks,
        candidate_items=candidate_items,
        random_state=args.seed,
        mu_batch_size=args.mu_batch_size,
        sigma_batch_size=args.sigma_batch_size,
        device=args.device,
    )
    model.train(user_events, user_intensity_labels, args.iterations, inner_iterations=args.inner_iterations)
    recommendations = model.predict(args.top_n)
    metrics = model.evaluate(track_user_counts, recommendations)

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.6f}")


if __name__ == "__main__":
    main()
