"""Minimal LeWM component used only by the discrete-action condition.

This class is loaded by Hydra in place of LeWM's continuous ``Embedder``.
It leaves the JEPA encoder, predictor, losses, model size, and training loop
unchanged.  With a frame stride above one, the upstream HDF5 reader preserves
the ordered dense token chunk, so the source tensor is ``(B, T, K)`` rather
than silently dropping the commands between sampled images.
"""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedder(nn.Module):
    """Embed one ordered discrete-action chunk per LeWM timestep."""

    def __init__(self, input_dim: int, emb_dim: int, num_tokens: int) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("TokenEmbedder requires at least one token per timestep")
        self.input_dim = input_dim
        self.embedding = nn.Embedding(num_embeddings=num_tokens, embedding_dim=emb_dim)
        if input_dim > 1:
            # Position is essential: [forward, turn-left] is not equivalent to
            # [turn-left, forward].  Projection produces one LeWM action
            # embedding per image-to-image transition while preserving order.
            self.position = nn.Parameter(torch.empty(1, input_dim, emb_dim))
            nn.init.normal_(self.position, std=0.02)
            self.chunk_projector = nn.Sequential(
                nn.LayerNorm(input_dim * emb_dim),
                nn.Linear(input_dim * emb_dim, emb_dim),
            )
        else:
            self.position = None
            self.chunk_projector = None

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        if action.ndim != 3 or action.shape[-1] != self.input_dim:
            raise ValueError(
                f"discrete action must have shape (B, T, {self.input_dim}), got {tuple(action.shape)}"
            )
        token_embedding = self.embedding(action.long())
        if self.input_dim == 1:
            return token_embedding.squeeze(-2)
        assert self.position is not None and self.chunk_projector is not None
        positioned = token_embedding + self.position
        return self.chunk_projector(positioned.flatten(start_dim=-2))
