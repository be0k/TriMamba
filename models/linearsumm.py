import torch
import torch.nn as nn

from models.linearsumm_blocks import (
    CrossModalFusionStack,
    FlatTemporalStack,
    apply_mask_to_output,
    make_attn_mask,
)


class LinearSummModalityEmbedding(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=3, embedding_dim=input_dim)

    def forward(self, x: torch.Tensor, modality_index: int) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        modality_tensor = torch.full(
            (batch_size, seq_len),
            modality_index,
            dtype=torch.long,
            device=x.device,
        )
        return self.embedding(modality_tensor)


class LinearSumm(nn.Module):
    """Per-timestep multimodal fusion followed by full-resolution Bi-Mamba TEL."""

    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        audio_dim: int,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        num_flat_layers: int = 3,
        num_fusion_layers: int = 1,
        modalities: str = "vta",
        get_attn_weights: bool = False,
        modality_dropout_prob: float = 0.0,
    ):
        super().__init__()
        if num_flat_layers < 1:
            raise ValueError("num_flat_layers must be positive")
        if not modalities or len(set(modalities)) != len(modalities) or set(modalities) - set("vta"):
            raise ValueError("modalities must be a nonempty subset of 'vta'")
        self.modalities = modalities
        self.get_attn_weights = get_attn_weights

        self.visual_proj = nn.Linear(visual_dim, input_dim)
        self.text_proj = nn.Linear(text_dim, input_dim)
        self.audio_proj = nn.Linear(audio_dim, input_dim)
        self.visual_ln = nn.LayerNorm(input_dim)
        self.text_ln = nn.LayerNorm(input_dim)
        self.audio_ln = nn.LayerNorm(input_dim)
        self.modality_embedding = LinearSummModalityEmbedding(input_dim)

        self.fusion_stack = CrossModalFusionStack(
            dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_layers=num_fusion_layers,
            modalities=modalities,
            modality_dropout_prob=modality_dropout_prob,
        )
        self.flat_stack = FlatTemporalStack(input_dim, num_flat_layers, dropout)
        self.final_norm = nn.LayerNorm(input_dim)
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        visual: torch.Tensor,
        text: torch.Tensor,
        audio: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if mask is not None:
            if mask.dtype != torch.bool or mask.shape != visual.shape[:2]:
                raise ValueError("mask must be boolean [batch, steps], True for valid timesteps")
            if ((~mask[:, :-1]) & mask[:, 1:]).any():
                raise ValueError("mask must describe right-padded sequences")

        visual = self.visual_ln(self.visual_proj(visual))
        text = self.text_ln(self.text_proj(text))
        audio = self.audio_ln(self.audio_proj(audio))

        attn_mask = make_attn_mask(mask) if mask is not None else None
        visual = apply_mask_to_output(visual, attn_mask)
        text = apply_mask_to_output(text, attn_mask)
        audio = apply_mask_to_output(audio, attn_mask)

        visual = visual + self.modality_embedding(visual, modality_index=0)
        text = text + self.modality_embedding(text, modality_index=1)
        audio = audio + self.modality_embedding(audio, modality_index=2)

        x, weights = self.fusion_stack(visual, text, audio, attn_mask)

        x = self.flat_stack(x, attn_mask)
        x = self.final_norm(x)
        return self.head(x).squeeze(-1), weights
