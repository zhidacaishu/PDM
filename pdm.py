"""Probabilistic disentangled model for music recommendation.

The model separates popularity-driven listening from personal-interest-driven
listening with variational inference. It is a script-friendly version of the
research notebook included in this repository.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from tqdm import tqdm

from utils import calculate_cr, calculate_ndcg, calculate_popularity, recommend_n


def _resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_random_seed(random_state: int, device: torch.device) -> None:
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if device.type == "cuda":
        torch.cuda.manual_seed(random_state)
        torch.cuda.manual_seed_all(random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ProbabilisticDisentangledModel:
    """Popularity-interest probabilistic topic model for implicit feedback."""

    def __init__(
        self,
        num_topics: int,
        alpha: float,
        beta: float,
        gamma: Sequence[float],
        zeta: float,
        delta: float,
        track_play_counts: Sequence[int | float],
        num_tracks: int,
        candidate_items: Sequence[Sequence[int]],
        random_state: int = 0,
        mu_batch_size: int = 2_000,
        sigma_batch_size: int = 2_000,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        _set_random_seed(random_state, self.device)

        self.num_topics = num_topics
        self.alpha_value = alpha
        self.beta_value = beta
        self.gamma_value = list(gamma)
        self.zeta_value = zeta
        self.delta_value = delta
        self.num_words = torch.tensor(num_tracks, device=self.device, dtype=torch.int32)
        self.cq = torch.tensor(track_play_counts, dtype=torch.float32, device=self.device)
        self.candidate_items = [list(items) for items in candidate_items]
        self.mu_batch_size = mu_batch_size
        self.sigma_batch_size = sigma_batch_size
        self.elbo_history: list[float] = []

    def _mu_batch_generator(
        self,
        word_occurrence_matrix: torch.Tensor,
        rho_matrix: torch.Tensor,
        eta_matrix: torch.Tensor,
    ):
        flattened_words = word_occurrence_matrix.view(-1)
        flattened_rho = rho_matrix.view(-1)
        flattened_eta = eta_matrix.contiguous().view(-1, eta_matrix.shape[-1])

        for start in range(0, word_occurrence_matrix.numel(), self.mu_batch_size):
            indices = flattened_words[start : start + self.mu_batch_size]
            batch_size = indices.shape[0]

            word_indicators = torch.zeros(batch_size, self.num_words.item(), device=self.device)
            word_indicators.scatter_(1, indices.unsqueeze(1), 1)

            rho_batch = flattened_rho[start : start + batch_size]
            eta_batch = flattened_eta[start : start + batch_size]

            yield torch.einsum("nv,n,nk->kv", word_indicators, rho_batch, eta_batch)

    def _sigma_batch_generator(
        self,
        word_occurrence_matrix: torch.Tensor,
        rho_matrix: torch.Tensor,
    ):
        flattened_words = word_occurrence_matrix.view(-1)
        flattened_rho = rho_matrix.view(-1)

        for start in range(0, word_occurrence_matrix.numel(), self.sigma_batch_size):
            indices = flattened_words[start : start + self.sigma_batch_size]
            batch_size = indices.shape[0]

            word_indicators = torch.zeros(batch_size, self.num_words.item(), device=self.device)
            word_indicators.scatter_(1, indices.unsqueeze(1), 1)

            rho_batch = flattened_rho[start : start + batch_size]
            yield torch.einsum("nv,n->v", word_indicators, rho_batch)

    def process_profiles(
        self,
        user_events: Sequence[Sequence[int]],
        user_intensity_labels: Sequence[int],
    ) -> None:
        """Initialize variational parameters from user listening profiles."""
        self.user_events = [list(events) for events in user_events]
        self.nu = torch.tensor([len(events) for events in self.user_events], device=self.device, dtype=torch.int32)
        self.num_docs = torch.tensor(len(self.user_events), device=self.device, dtype=torch.int32)
        self.num_intensity = torch.tensor(max(user_intensity_labels) + 1, device=self.device, dtype=torch.int32)
        self.max_len = torch.max(self.nu).to(self.device).to(torch.int32)

        self.alpha = self.alpha_value * torch.ones(self.num_topics, device=self.device)
        self.beta = self.beta_value * torch.ones(self.num_words, device=self.device)
        self.gamma = torch.tensor(self.gamma_value, device=self.device)
        self.zeta = self.zeta_value * torch.ones(self.num_words, device=self.device)
        self.delta = self.delta_value * torch.ones(self.num_intensity, device=self.device)

        max_len = self.max_len.item()
        self.mask = torch.tensor(
            [[1] * len(events) + [0] * (max_len - len(events)) for events in self.user_events],
            dtype=torch.bool,
            device=self.device,
        )

        self.tau = torch.distributions.Gamma(100.0, 0.01).sample((self.num_docs, self.num_topics)).to(self.device)
        eta = torch.distributions.Dirichlet(
            torch.ones(self.num_docs, self.max_len, self.num_topics),
        ).sample().to(self.device)
        self.eta = torch.einsum("unk,un->unk", eta, self.mask)
        self.rho = torch.einsum(
            "un,un->un",
            torch.distributions.Beta(
                torch.ones(self.num_docs, self.max_len),
                torch.ones(self.num_docs, self.max_len),
            ).sample().to(self.device),
            self.mask,
        )
        self.lamda = torch.distributions.Gamma(100.0, 0.01).sample((self.num_docs, 2)).to(self.device)
        self.iota = torch.distributions.Beta(torch.ones(self.num_docs), torch.ones(self.num_docs)).sample().to(self.device)
        self.mu = torch.distributions.Gamma(100.0, 0.01).sample((self.num_topics, self.num_words)).to(self.device)
        self.sigma = torch.distributions.Gamma(100.0, 0.01).sample((self.num_words,)).to(self.device)
        self.kappa = torch.distributions.Gamma(100.0, 0.01).sample((2, self.num_intensity)).to(self.device)
        self.word_occurrence_matrix = torch.tensor(
            [events + [0] * (max_len - len(events)) for events in self.user_events],
            dtype=torch.int64,
            device=self.device,
        )
        self.user_intensity_labels = torch.tensor(user_intensity_labels, device=self.device)

    def update_variational_parameters(self, inner_iterations: int = 50) -> None:
        """Run one outer-loop variational update."""
        mu_kun = torch.stack(
            [
                self.mu[k].index_select(0, self.word_occurrence_matrix.view(-1)).view(self.word_occurrence_matrix.shape)
                for k in range(self.num_topics)
            ],
        )
        self.sigma_un = self.sigma[self.word_occurrence_matrix]
        self.kappa_u = self.kappa[:, self.user_intensity_labels]

        for _ in range(inner_iterations):
            self.tau = torch.einsum("unk->uk", self.eta) + self.alpha

            eta_factor1 = (
                torch.digamma(self.tau)
                - torch.digamma(torch.sum(self.tau, dim=1)).unsqueeze(1)
            ).unsqueeze(1)
            eta_factor2 = torch.einsum(
                "un,unk->unk",
                (1 - self.rho) * self.mask,
                torch.digamma(mu_kun).permute(1, 2, 0) - torch.digamma(torch.sum(self.mu, dim=1)),
            )
            shifted_eta = eta_factor1 + eta_factor2
            shifted_eta = shifted_eta - torch.max(shifted_eta, dim=2)[0].unsqueeze(2)
            self.eta = torch.einsum(
                "unk,un->unk",
                torch.exp(shifted_eta).div_(torch.exp(shifted_eta).sum(dim=-1, keepdim=True)),
                self.mask,
            )

            rho_factor1 = -(torch.digamma(self.sigma_un) * self.mask) + torch.digamma(torch.sum(self.sigma))
            rho_factor2 = torch.einsum(
                "unk,unk->un",
                self.eta,
                torch.digamma(mu_kun).permute(1, 2, 0) - torch.digamma(torch.sum(self.mu, dim=1)),
            )
            rho_factor3 = (torch.digamma(self.lamda[:, 1]) - torch.digamma(self.lamda[:, 0])).unsqueeze(1)
            self.rho = torch.einsum(
                "un,un->un",
                1 / (1 + torch.exp(rho_factor1 + rho_factor2 + rho_factor3)),
                self.mask,
            )

            self.lamda = torch.stack(
                (
                    torch.sum(self.rho, dim=1) + self.iota + self.gamma[0],
                    torch.sum((1 - self.rho) * self.mask, dim=1) + 1 - self.iota + self.gamma[1],
                ),
            ).T

            iota_factor1 = -torch.digamma(self.lamda[:, 0]) + torch.digamma(self.lamda[:, 1])
            iota_factor2 = torch.digamma(self.kappa_u[0, :]) - torch.digamma(self.kappa_u[1, :])
            iota_factor3 = -torch.digamma(torch.sum(self.kappa[0])) + torch.digamma(torch.sum(self.kappa[1]))
            self.iota = 1 / (1 + torch.exp(iota_factor1 + iota_factor2 + iota_factor3))

        self.mu = torch.ones(self.num_topics, self.num_words, device=self.device) * self.beta
        for tmp_mu in self._mu_batch_generator(self.word_occurrence_matrix, (1 - self.rho) * self.mask, self.eta):
            self.mu += tmp_mu

        self.sigma = self.cq + self.zeta
        for tmp_sigma in self._sigma_batch_generator(self.word_occurrence_matrix, self.rho):
            self.sigma += tmp_sigma

        uf_matrix = torch.zeros((self.num_docs, self.num_intensity), device=self.device)
        uf_matrix.scatter_(1, self.user_intensity_labels.unsqueeze(1), 1)
        self.kappa[0] = self.delta + torch.einsum("u,uf->f", 1 - self.iota, uf_matrix)
        self.kappa[1] = self.delta + torch.einsum("u,uf->f", self.iota, uf_matrix)

    def train(
        self,
        user_events: Sequence[Sequence[int]],
        user_intensity_labels: Sequence[int],
        iterations: int,
        inner_iterations: int = 50,
    ) -> None:
        """Fit the model with variational inference."""
        self.process_profiles(user_events, user_intensity_labels)
        for _ in tqdm(range(iterations), desc="Training PDM"):
            self.update_variational_parameters(inner_iterations=inner_iterations)

    def predict(self, top_n: int) -> list[list[int]]:
        """Predict top-N recommendations from the candidate set for each user."""
        normalized_mu = self.mu / torch.sum(self.mu, dim=1, keepdim=True)
        normalized_lamda = self.lamda / torch.sum(self.lamda, dim=1).unsqueeze(dim=1)
        normalized_sigma = self.sigma / torch.sum(self.sigma)
        normalized_tau = self.tau / torch.sum(self.tau, dim=1).unsqueeze(dim=1)

        item_probability_matrix = torch.einsum(
            "u,uk,kv->uv",
            normalized_lamda[:, 1].cpu(),
            normalized_tau.cpu(),
            normalized_mu.cpu(),
        )
        item_probability_matrix += torch.ger(normalized_lamda[:, 0].cpu(), normalized_sigma.cpu())

        return recommend_n(item_probability_matrix, self.candidate_items, top_n)

    def evaluate(
        self,
        track_user_counts: Sequence[int | float],
        recommendations: Sequence[Sequence[int]],
    ) -> dict[str, float]:
        """Evaluate recommendation quality and average top-1 popularity."""
        top_n = len(recommendations[0]) if recommendations else 0
        top_1_recommendations = [items[0] for items in recommendations if items]

        return {
            f"CR@{top_n}": calculate_cr(recommendations, self.candidate_items),
            f"NDCG@{top_n}": calculate_ndcg(recommendations, self.candidate_items),
            "top1_popularity": calculate_popularity(track_user_counts, top_1_recommendations),
        }


class HB_Rec(ProbabilisticDisentangledModel):
    """Backward-compatible wrapper for the original notebook API."""

    def __init__(
        self,
        num_topics: int,
        alpha: float,
        beta: float,
        gamma: Sequence[float],
        zeta: float,
        delta: float,
        cq: Sequence[int | float],
        random_state: int,
        mu_batch: int,
        sigma_batch: int,
        num_tracks: int,
        predict_candidate_list: Sequence[Sequence[int]],
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(
            num_topics=num_topics,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            zeta=zeta,
            delta=delta,
            track_play_counts=cq,
            num_tracks=num_tracks,
            candidate_items=predict_candidate_list,
            random_state=random_state,
            mu_batch_size=mu_batch,
            sigma_batch_size=sigma_batch,
            device=device,
        )

    def train_model(
        self,
        user_events_list: Sequence[Sequence[int]],
        user_count_list: Sequence[int],
        iter_times: int,
        is_draw_ELBO: bool = False,
    ) -> None:
        if is_draw_ELBO:
            raise NotImplementedError("ELBO animation is available only in the original notebook workflow.")
        self.train(user_events_list, user_count_list, iter_times)

