"""
Dual-Branch Vision Transformer for circRNA-miRNA interaction prediction.

Architecture:
    miRNA (3ch CGR 64x64) → miRNA ViT → CLS embedding (dim D)
    circRNA (1ch CGR 64x64) → circRNA ViT → CLS embedding (dim D)
    [miRNA_CLS, circRNA_CLS] → concatenated embedding (dim 2D) → XGBoost classifier

This script defines the ViT model for embedding extraction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Image to Patch Embedding."""
    def __init__(self, img_size=64, patch_size=8, in_chans=1, embed_dim=256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H/patch, W/patch)
        x = x.flatten(2)  # (B, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class Attention(nn.Module):
    """Multi-head Self Attention."""
    def __init__(self, embed_dim=256, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, mlp_ratio=4., drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads=num_heads, qkv_bias=True,
                              attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = Mlp(in_features=embed_dim, hidden_features=mlp_hidden, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SingleViT(nn.Module):
    """
    Single-branch Vision Transformer.

    Takes a single CGR image and outputs a CLS token embedding.

    Args:
        img_size: CGR image size (default 64 for kmer=6)
        patch_size: patch size (default 8)
        in_chans: input channels (1 for circRNA, 3 for miRNA)
        embed_dim: embedding dimension
        depth: number of transformer blocks
        num_heads: number of attention heads
    """
    def __init__(self, img_size=64, patch_size=8, in_chans=1,
                 embed_dim=256, depth=6, num_heads=8, drop=0.1):
        super().__init__()

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        n_patches = self.patch_embed.n_patches

        # CLS token and position embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, drop=drop, attn_drop=drop)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Initialize weights
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # x: (B, C, H, W)
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)

        # Add CLS token
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # (B, 1+n_patches, embed_dim)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        # Output only CLS token
        x = self.norm(x)
        return x[:, 0]  # (B, embed_dim)


class DualBranchViT(nn.Module):
    """
    Dual-Branch Vision Transformer.

    miRNA branch: 3ch CGR → ViT → CLS embedding (dim embed_dim)
    circRNA branch: 1ch CGR → ViT → CLS embedding (dim embed_dim)
    Concatenated → final embedding (dim 2*embed_dim)

    This embedding is then used as input to XGBoost.
    """
    def __init__(self, img_size=64, patch_size=8, embed_dim=256,
                 depth=6, num_heads=8, drop=0.1):
        super().__init__()

        self.mirna_vit = SingleViT(
            img_size=img_size, patch_size=patch_size,
            in_chans=3, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, drop=drop
        )
        self.circ_vit = SingleViT(
            img_size=img_size, patch_size=patch_size,
            in_chans=1, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, drop=drop
        )
        self.embed_dim = embed_dim

    def forward(self, mirna_cgr, circ_cgr):
        """
        Args:
            mirna_cgr: (B, 3, H, W) miRNA CGR tensor
            circ_cgr: (B, 1, H, W) circRNA CGR tensor

        Returns:
            embedding: (B, 2*embed_dim) concatenated CLS embeddings
        """
        mirna_embed = self.mirna_vit(mirna_cgr)  # (B, embed_dim)
        circ_embed = self.circ_vit(circ_cgr)     # (B, embed_dim)
        embedding = torch.cat([mirna_embed, circ_embed], dim=1)  # (B, 2*embed_dim)
        return embedding


if __name__ == '__main__':
    # Quick test
    model = DualBranchViT(img_size=64, patch_size=8, embed_dim=256, depth=6)
    mirna = torch.randn(4, 3, 64, 64)
    circ = torch.randn(4, 1, 64, 64)
    emb = model(mirna, circ)
    print(f"Input: miRNA {mirna.shape}, circRNA {circ.shape}")
    print(f"Output embedding: {emb.shape}")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    # Save model architecture info
    n_mirna = sum(p.numel() for p in model.mirna_vit.parameters())
    n_circ = sum(p.numel() for p in model.circ_vit.parameters())
    print(f"miRNA ViT params: {n_mirna:,}")
    print(f"circRNA ViT params: {n_circ:,}")