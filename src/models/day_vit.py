"""
DayViT: Day-Tokenized Compact Vision Transformer Architecture
Custom designed for native 7x24 spatio-temporal cellular throughput matrices.

Key Features:
- Day-as-Token Tokenization: Projects each 24-hour diurnal profile directly to an embedding vector.
- Ultra-compact parameter footprint (~58.8K trainable parameters).
- Pre-LayerNorm (norm_first=True) for stable and rapid gradient convergence.
- Multi-Head Self-Attention capturing inter-day temporal dependencies.
"""
import torch
import torch.nn as nn


class DayViT(nn.Module):
    """
    DayViT Architecture for 7x24 Spatio-Temporal Matrix Classification.
    """
    def __init__(
        self,
        num_classes: int = 4,
        embed_dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 3,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        token_mode: str = "day",
        use_pos_embed: bool = True,
    ):
        super().__init__()
        token_mode_clean = token_mode.lower().strip()
        if token_mode_clean not in ("day", "hour"):
            raise ValueError(f"Unsupported token_mode '{token_mode}'. Expected 'day' or 'hour'.")

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.token_mode = token_mode_clean
        self.use_pos_embed = bool(use_pos_embed)

        num_tokens = 7 if self.token_mode == "day" else 24
        in_features = 24 if self.token_mode == "day" else 7

        # 1. Token-wise Linear Projection: (B, 7, 24) -> (B, 7, embed_dim) or (B, 24, 7) -> (B, 24, embed_dim)
        self.day_proj = nn.Linear(in_features, embed_dim)

        # 2. [CLS] Token & 1D Positional Embedding (num_tokens + 1 CLS)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        # 3. Transformer Encoder Blocks (Pre-LN, GELU, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True  # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. Final LayerNorm & Classification Head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()
        if not self.use_pos_embed:
            self.pos_embed.requires_grad_(False)

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.day_proj.weight)
        if self.day_proj.bias is not None:
            nn.init.zeros_(self.day_proj.bias)
        nn.init.xavier_uniform_(self.head.weight)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape (Batch_Size, 7, 24)
        Returns:
            logits: Tensor of shape (Batch_Size, num_classes)
        """
        B = x.shape[0]
        if self.token_mode == "hour":
            x = x.transpose(1, 2).contiguous()

        # Tokenize slices: (B, N_tok, in_dim) -> (B, N_tok, embed_dim)
        tokens = self.day_proj(x)

        # Prepend [CLS] Token: (B, N_tok + 1, embed_dim)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_tok = torch.cat((cls_tokens, tokens), dim=1)

        # Add Positional Embedding if enabled
        if self.use_pos_embed:
            x_tok = x_tok + self.pos_embed
        x_tok = self.pos_drop(x_tok)

        # Transformer Encoder
        out = self.transformer(x_tok)

        # Extract [CLS] Token Representation
        cls_rep = self.norm(out[:, 0])

        # Classification Head
        return self.head(cls_rep)

    def forward_with_attention(self, x: torch.Tensor):
        """
        Forward pass returning both classification logits and per-layer attention maps.
        Returns:
            logits: Tensor of shape (Batch_Size, num_classes)
            attn_maps: List of Tensors, each of shape (Batch_Size, num_tokens + 1, num_tokens + 1)
        """
        B = x.shape[0]
        if self.token_mode == "hour":
            x = x.transpose(1, 2).contiguous()

        tokens = self.day_proj(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_tok = torch.cat((cls_tokens, tokens), dim=1)

        if self.use_pos_embed:
            x_tok = x_tok + self.pos_embed
        h = self.pos_drop(x_tok)

        attn_maps = []
        for layer in self.transformer.layers:
            h_norm1 = layer.norm1(h)
            attn_out, attn_weights = layer.self_attn(
                h_norm1,
                h_norm1,
                h_norm1,
                need_weights=True,
                average_attn_weights=True,
            )
            h = h + layer.dropout1(attn_out)

            h_norm2 = layer.norm2(h)
            ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(h_norm2))))
            h = h + layer.dropout2(ff_out)
            attn_maps.append(attn_weights)

        cls_rep = self.norm(h[:, 0])
        logits = self.head(cls_rep)
        return logits, attn_maps


# Alias for backwards compatibility
CustomTrafficViT = DayViT
