"""Core RiNALMo-HierAttn neural modules and FAMO multitask optimizer."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FAMO:
    """
    Fast Adaptive Multitask Optimization (Liu et al., NeurIPS 2023).
    Balances tasks so their log-losses decrease at an equal relative rate.
    """

    def __init__(self, n_tasks: int, device: torch.device, gamma: float = 0.01, w_lr: float = 0.025):
        self.min_losses = torch.zeros(n_tasks, device=device)
        self.w = torch.zeros(n_tasks, device=device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=w_lr, weight_decay=gamma)
        self.prev_loss = None

    def get_weighted_loss(self, losses: torch.Tensor) -> torch.Tensor:
        self.prev_loss = losses.detach()
        z = F.softmax(self.w, dim=-1)
        D = losses - self.min_losses + 1e-8
        c = (z / D.detach()).sum().detach()
        return (torch.log(D) * z / c).sum()

    def update(self, curr_loss: torch.Tensor) -> None:
        if self.prev_loss is None:
            return
        delta = (
            torch.log(self.prev_loss - self.min_losses + 1e-8)
            - torch.log(curr_loss.detach() - self.min_losses + 1e-8)
        )
        with torch.enable_grad():
            d = torch.autograd.grad(F.softmax(self.w, dim=-1), self.w, grad_outputs=delta)[0]
        self.w_opt.zero_grad()
        self.w.grad = d
        self.w_opt.step()

    def weights(self):
        return F.softmax(self.w.detach(), dim=-1).cpu().tolist()


class MaskedLightAttention(nn.Module):
    """Mask-aware 1D convolutional light attention pooling over sequence length."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.attn_conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2
        )

    def forward(self, x_cl: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_logits = self.attn_conv(x_cl)
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = F.softmax(attn_logits, dim=-1)
        return (x_cl * attn_weights).sum(dim=-1)


class CosineClassifier(nn.Module):
    """L2-normalized cosine classifier with capped learnable temperature."""

    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 16.0, max_scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.max_scale = max_scale

    def forward(self, x: torch.Tensor, return_cosine: bool = False):
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        cos_sim = F.linear(x_norm, w_norm)
        scale = self.log_scale.exp().clamp(1.0, self.max_scale)
        logits = scale * cos_sim
        if return_cosine:
            return logits, cos_sim
        return logits


class RiNALMoHierAttn(nn.Module):
    """
    4-layer hierarchical attention head over frozen RiNALMo-giga token embeddings.
    Outputs Order, Family, and Genus logits (and optional Genus cosine / z_genus).
    """

    def __init__(self, in_dim: int, tab_dim: int, n_order: int, n_family: int, n_genus: int):
        super().__init__()
        self.conv_k3 = nn.Conv1d(in_dim, 256, kernel_size=3, padding=1)
        self.conv_k9 = nn.Conv1d(in_dim, 256, kernel_size=9, padding=4)
        self.front_norm = nn.LayerNorm(512)
        self.front_drop = nn.Dropout(0.25)

        self.attn_order = MaskedLightAttention(512, kernel_size=9)
        self.attn_family = MaskedLightAttention(512, kernel_size=9)
        self.attn_genus = MaskedLightAttention(512, kernel_size=5)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        self.proj_order = nn.Sequential(
            nn.Linear(512 + 64, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2)
        )
        self.proj_family = nn.Sequential(
            nn.Linear(512 + 64, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2)
        )
        self.proj_genus = nn.Sequential(
            nn.Linear(1024 + 64, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2)
        )

        self.head_order = CosineClassifier(512, n_order, init_scale=16.0, max_scale=30.0)
        self.head_family = CosineClassifier(512, n_family, init_scale=16.0, max_scale=30.0)
        self.head_genus = CosineClassifier(512, n_genus, init_scale=16.0, max_scale=30.0)

    def forward(
        self,
        x_bld: torch.Tensor,
        mask: torch.Tensor,
        tab: torch.Tensor,
        return_cosine: bool = False,
        return_z_genus: bool = False,
    ):
        x_cl = x_bld.transpose(1, 2)
        h = torch.cat([self.conv_k3(x_cl), self.conv_k9(x_cl)], dim=1)
        h = h.transpose(1, 2)
        h = self.front_drop(F.gelu(self.front_norm(h)))
        h = h * mask.unsqueeze(-1).to(h.dtype)
        h_cl = h.transpose(1, 2)

        p_order = self.attn_order(h_cl, mask)
        p_family = self.attn_family(h_cl, mask)

        p_genus_attn = self.attn_genus(h_cl, mask)
        p_genus_max = h_cl.masked_fill(~mask.unsqueeze(1), -1e4).max(dim=-1).values
        p_genus = torch.cat([p_genus_attn, p_genus_max], dim=-1)

        t_emb = self.tab_mlp(tab)

        z_order = self.proj_order(torch.cat([p_order, t_emb], dim=-1))
        z_family = self.proj_family(torch.cat([p_family, t_emb], dim=-1))
        z_genus = self.proj_genus(torch.cat([p_genus, t_emb], dim=-1))

        lo = self.head_order(z_order)
        lf = self.head_family(z_family)
        if return_cosine:
            lg, cos_g = self.head_genus(z_genus, return_cosine=True)
            if return_z_genus:
                return lo, lf, lg, cos_g, z_genus
            return lo, lf, lg, cos_g

        lg = self.head_genus(z_genus)
        if return_z_genus:
            return lo, lf, lg, z_genus
        return lo, lf, lg
