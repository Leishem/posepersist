"""Atom-pairwise E(3)-equivariant SAPT energy model (reimplemented from AP-Net design).

Coordinates are Angstrom. Energies are kcal/mol (negative = attractive).
No AP-Net code or weights are imported or used.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

# Electrostatic Coulomb constant in kcal * Angstrom / e^2.
COULOMB_KCAL_A_E2 = 332.063713


def smooth_cutoff(dist_a: torch.Tensor, cutoff_a: float = 8.0, onset_a: float = 6.0) -> torch.Tensor:
    """C^2 quintic switching function decaying smoothly from 1 to 0 by `cutoff_a` (Angstrom)."""
    u = torch.clamp((dist_a - onset_a) / max(cutoff_a - onset_a, 1e-6), min=0.0, max=1.0)
    return 1.0 - (10.0 * u.pow(3) - 15.0 * u.pow(4) + 6.0 * u.pow(5))


def radial_bessel_basis(
    dist_a: torch.Tensor,
    *,
    num_basis: int = 16,
    cutoff_a: float = 8.0,
) -> torch.Tensor:
    """Smooth radial Bessel basis enveloped by `smooth_cutoff`. Input `dist_a` is Angstrom."""
    d_safe = torch.clamp(dist_a, min=1e-4).unsqueeze(-1)
    freq = torch.arange(1, num_basis + 1, device=dist_a.device, dtype=dist_a.dtype) * (math.pi / cutoff_a)
    norm = math.sqrt(2.0 / cutoff_a)
    env = smooth_cutoff(dist_a, cutoff_a=cutoff_a, onset_a=0.75 * cutoff_a).unsqueeze(-1)
    return norm * (torch.sin(freq * d_safe) / d_safe) * env


class _EquivariantMonomerBlock(nn.Module):
    """One intra-monomer e3nn message-passing layer producing scalars (0e) and vectors (1o)."""

    def __init__(self, hidden_dim: int, vec_dim: int, num_radial: int) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(f"{hidden_dim}x0e + {vec_dim}x1o")
        self.irreps_sh = o3.Irreps("1x0e + 1x1o")
        self.irreps_out = o3.Irreps(f"{hidden_dim}x0e + {vec_dim}x1o")
        self.tp = o3.FullyConnectedTensorProduct(
            self.irreps_in,
            self.irreps_sh,
            self.irreps_out,
            shared_weights=False,
        )
        self.weight_net = nn.Sequential(
            nn.Linear(num_radial, 64),
            nn.SiLU(),
            nn.Linear(64, self.tp.weight_numel),
        )
        self.self_lin = o3.Linear(self.irreps_in, self.irreps_out)
        self.scalar_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.hidden_dim = hidden_dim

    def forward(
        self,
        node_feat: torch.Tensor,
        pos_a: torch.Tensor,
        intra_cutoff_a: float = 5.0,
        *,
        edge_pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Update monomer atom features. `pos_a` has shape `(N, 3)` in Angstrom."""
        n = pos_a.shape[0]
        if n <= 1:
            return node_feat
        if edge_pairs is None:
            diff = pos_a.unsqueeze(1) - pos_a.unsqueeze(0)  # (N, N, 3)
            dist = torch.linalg.norm(diff, dim=-1)
            mask = (dist > 1e-4) & (dist < intra_cutoff_a)
            src, dst = torch.where(mask)
            if src.numel() == 0:
                return node_feat
            rel_vec = diff[src, dst]
            edge_len = dist[src, dst]
        else:
            src, dst = edge_pairs
            if src.numel() == 0:
                return node_feat
            rel_vec = pos_a[src] - pos_a[dst]
            edge_len = torch.linalg.norm(rel_vec, dim=-1)

        sh = o3.spherical_harmonics(self.irreps_sh, rel_vec, normalize=True, normalization="component")
        rbf = radial_bessel_basis(edge_len, num_basis=self.weight_net[0].in_features, cutoff_a=intra_cutoff_a)
        weights = self.weight_net(rbf)
        msg = self.tp(node_feat[src], sh, weights)

        agg = torch.zeros(node_feat.shape[0], node_feat.shape[1], device=msg.device, dtype=msg.dtype)
        agg.index_add_(0, dst, msg)
        deg_cnt = torch.zeros(node_feat.shape[0], device=msg.device, dtype=msg.dtype)
        deg_cnt.index_add_(0, dst, torch.ones(dst.shape[0], device=msg.device, dtype=msg.dtype))
        deg = torch.clamp(deg_cnt, min=1.0).unsqueeze(-1)
        out = self.self_lin(node_feat).to(msg.dtype) + agg / deg
        scalars = self.scalar_gate(out[:, : self.hidden_dim])
        vectors = out[:, self.hidden_dim :].to(scalars.dtype)
        return torch.cat([scalars, vectors], dim=-1)


class MonomerEncoder(nn.Module):
    """Equivariant encoder mapping one monomer to atom embeddings, charges, dipoles, and C6."""

    def __init__(
        self,
        *,
        max_z: int = 100,
        hidden_dim: int = 48,
        vec_dim: int = 8,
        num_layers: int = 2,
        num_radial: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vec_dim = vec_dim
        self.emb = nn.Embedding(max_z + 1, hidden_dim)
        self.layers = nn.ModuleList(
            [_EquivariantMonomerBlock(hidden_dim, vec_dim, num_radial) for _ in range(num_layers)]
        )
        self.charge_head = nn.Linear(hidden_dim, 1)
        self.c6_head = nn.Linear(hidden_dim, 1)
        self.dipole_head = o3.Linear(o3.Irreps(f"{vec_dim}x1o"), o3.Irreps("1x1o"))

    def forward(
        self,
        z: torch.Tensor,
        pos_a: torch.Tensor,
        total_charge: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode monomer `(z, pos_a)`. Coordinates are Angstrom, charges are e.

        Returns `(scalars, charges, dipoles, c6)`.
        """
        scalars = self.emb(torch.clamp(z.long(), min=0, max=self.emb.num_embeddings - 1))
        vectors = torch.zeros(z.shape[0], self.vec_dim * 3, device=pos_a.device, dtype=pos_a.dtype)
        feat = torch.cat([scalars, vectors], dim=-1)
        for layer in self.layers:
            feat = layer(feat, pos_a)
        h = feat[:, : self.hidden_dim]
        vec = feat[:, self.hidden_dim :]

        raw_q = self.charge_head(h).squeeze(-1)
        # Conserve exact monomer formal charge
        q = raw_q - (raw_q.sum() - total_charge) / max(1, raw_q.numel())
        dipoles = self.dipole_head(vec)  # (N, 3) equivariant 1o vector
        c6 = F.softplus(self.c6_head(h).squeeze(-1)) + 1e-4
        return h, q, dipoles, c6


class PairwiseSAPTEnergyModel(nn.Module):
    """Atom-pairwise physics-constrained 4-component SAPT energy predictor.

    Inputs: coordinates in Angstrom, atomic numbers, formal charges.
    Outputs: per-pair tensor `(N_A, N_B, 4)` and summed dimer vector `(4,)` in
    kcal/mol ordered `[elst, exch, ind, disp]` (negative = attractive).
    Every pair term vanishes smoothly at `cutoff_a = 8.0` Angstrom.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 48,
        vec_dim: int = 8,
        num_layers: int = 2,
        num_radial: int = 16,
        cutoff_a: float = 8.0,
    ) -> None:
        super().__init__()
        self.cutoff_a = cutoff_a
        self.encoder = MonomerEncoder(
            hidden_dim=hidden_dim,
            vec_dim=vec_dim,
            num_layers=num_layers,
            num_radial=num_radial,
        )
        pair_in = 2 * hidden_dim + num_radial + 3  # symmetric atom pair + rbf + dipole invariants
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 5),  # [elst_sr, exch_amp, exch_decay, ind_amp, ind_decay]
        )
        self.c6_damping = nn.Parameter(torch.tensor(2.2))

    def forward_pair_matrix(
        self,
        z_a: torch.Tensor,
        pos_a: torch.Tensor,
        z_b: torch.Tensor,
        pos_b: torch.Tensor,
        *,
        charge_a: float = 0.0,
        charge_b: float = 0.0,
    ) -> torch.Tensor:
        """Predict `(N_A, N_B, 4)` SAPT components `[elst, exch, ind, disp]` in kcal/mol."""
        h_a, q_a, mu_a, c6_a = self.encoder(z_a, pos_a, total_charge=charge_a)
        h_b, q_b, mu_b, c6_b = self.encoder(z_b, pos_b, total_charge=charge_b)

        diff = pos_b.unsqueeze(0) - pos_a.unsqueeze(1)  # (N_A, N_B, 3)
        dist = torch.linalg.norm(diff, dim=-1)  # (N_A, N_B) Angstrom
        d_safe = torch.clamp(dist, min=0.25)
        u_ab = diff / d_safe.unsqueeze(-1)
        cut = smooth_cutoff(dist, cutoff_a=self.cutoff_a, onset_a=self.cutoff_a - 2.0)

        rbf = radial_bessel_basis(dist.reshape(-1), num_basis=16, cutoff_a=self.cutoff_a).reshape(
            dist.shape[0], dist.shape[1], -1
        )
        # Rotation-invariant scalar products of equivariant dipoles
        dot_a = (mu_a.unsqueeze(1) * u_ab).sum(dim=-1, keepdim=True)
        dot_b = (mu_b.unsqueeze(0) * u_ab).sum(dim=-1, keepdim=True)
        dot_ab = (mu_a.unsqueeze(1) * mu_b.unsqueeze(0)).sum(dim=-1, keepdim=True)

        ha_exp = h_a.unsqueeze(1).expand(-1, h_b.shape[0], -1)
        hb_exp = h_b.unsqueeze(0).expand(h_a.shape[0], -1, -1)
        # Symmetrize monomer embeddings so monomer order invariance holds on identical pairs
        h_sum = ha_exp + hb_exp
        h_prod = ha_exp * hb_exp
        pair_feat = torch.cat([h_sum, h_prod, rbf, dot_a * dot_b, dot_a - dot_b, dot_ab], dim=-1)
        raw = self.pair_mlp(pair_feat)

        # 1. Electrostatics: damped Coulomb + short-range neural term, switched off by cutoff
        coulomb = COULOMB_KCAL_A_E2 * (q_a.unsqueeze(1) * q_b.unsqueeze(0)) * torch.erf(0.9 * d_safe) / d_safe
        elst_sr = raw[..., 0] * torch.exp(-0.8 * d_safe)
        elst = (coulomb + elst_sr) * cut

        # 2. Exchange: strictly positive short-range repulsion
        exch_amp = F.softplus(raw[..., 1]) + 0.5
        exch_decay = F.softplus(raw[..., 2]) + 1.2
        exch = exch_amp * torch.exp(-exch_decay * d_safe) * cut

        # 3. Induction: strictly attractive (<= 0) short/mid-range polarization
        ind_amp = F.softplus(raw[..., 3])
        ind_decay = F.softplus(raw[..., 4]) + 0.7
        ind = -ind_amp * torch.exp(-ind_decay * d_safe) * cut

        # 4. Dispersion: strictly attractive -C6 / (r^6 + R0^6) tail switched to 0 at 8 A
        c6_pair = torch.sqrt(c6_a.unsqueeze(1) * c6_b.unsqueeze(0)) * 30.0
        r0_6 = F.softplus(self.c6_damping).pow(6)
        disp = -(c6_pair / (d_safe.pow(6) + r0_6)) * cut

        return torch.stack([elst, exch, ind, disp], dim=-1)

    def forward(
        self,
        z_a: torch.Tensor,
        pos_a: torch.Tensor,
        z_b: torch.Tensor,
        pos_b: torch.Tensor,
        *,
        charge_a: float = 0.0,
        charge_b: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Predict pair matrix `(N_A, N_B, 4)` and exact dimer sums `(4,)` & scalar total (kcal/mol)."""
        pairs = self.forward_pair_matrix(z_a, pos_a, z_b, pos_b, charge_a=charge_a, charge_b=charge_b)
        components = pairs.sum(dim=(0, 1))
        total = components.sum()
        return {"pair_components": pairs, "components": components, "total": total}

    def _encode_monomer_batch(
        self,
        z_cat: torch.Tensor,
        pos_cat: torch.Tensor,
        monomer_idx: torch.Tensor,
        charges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `B` disjoint monomers in one batched e3nn forward pass (Angstrom, e)."""
        enc = self.encoder
        n_batch = int(charges.shape[0])
        same = monomer_idx.unsqueeze(1) == monomer_idx.unsqueeze(0)
        dist = torch.linalg.norm(pos_cat.unsqueeze(1) - pos_cat.unsqueeze(0), dim=-1)
        src, dst = torch.where(same & (dist > 1e-4) & (dist < 5.0))

        scalars = enc.emb(torch.clamp(z_cat.long(), min=0, max=enc.emb.num_embeddings - 1))
        vectors = torch.zeros(z_cat.shape[0], enc.vec_dim * 3, device=pos_cat.device, dtype=pos_cat.dtype)
        feat = torch.cat([scalars, vectors], dim=-1)
        monomer_edge_cnt = torch.zeros(n_batch, device=pos_cat.device, dtype=torch.long)
        if src.numel() > 0:
            monomer_edge_cnt.index_add_(0, monomer_idx[src], torch.ones(src.shape[0], device=pos_cat.device, dtype=torch.long))
        atom_keep_prev = (monomer_edge_cnt[monomer_idx] == 0).unsqueeze(-1)
        for layer in enc.layers:
            if src.numel() > 0:
                updated = layer(feat, pos_cat, edge_pairs=(src, dst))
                feat = torch.where(atom_keep_prev, feat, updated)
        h = feat[:, : enc.hidden_dim]
        vec = feat[:, enc.hidden_dim :]

        raw_q = enc.charge_head(h).squeeze(-1)
        q_sum = torch.zeros(n_batch, device=raw_q.device, dtype=raw_q.dtype)
        q_sum.index_add_(0, monomer_idx, raw_q)
        counts = torch.zeros(n_batch, device=raw_q.device, dtype=raw_q.dtype)
        counts.index_add_(0, monomer_idx, torch.ones_like(raw_q))
        corr = (q_sum - charges.to(raw_q.dtype)) / torch.clamp(counts, min=1.0)
        q = raw_q - corr[monomer_idx]

        dipoles = enc.dipole_head(vec)
        c6 = F.softplus(enc.c6_head(h).squeeze(-1)) + 1e-4
        return h, q, dipoles, c6

    def forward_batch(
        self,
        z_a_list: list[torch.Tensor],
        pos_a_list: list[torch.Tensor],
        z_b_list: list[torch.Tensor],
        pos_b_list: list[torch.Tensor],
        charge_a_list: torch.Tensor,
        charge_b_list: torch.Tensor,
    ) -> torch.Tensor:
        """Exact batched `(B, 4)` SAPT component predictions in kcal/mol."""
        n_batch = len(z_a_list)
        device = charge_a_list.device
        idx_a = torch.cat([torch.full((len(z),), i, dtype=torch.long, device=device) for i, z in enumerate(z_a_list)])
        idx_b = torch.cat([torch.full((len(z),), i, dtype=torch.long, device=device) for i, z in enumerate(z_b_list)])
        z_a_cat = torch.cat(z_a_list)
        pos_a_cat = torch.cat(pos_a_list)
        z_b_cat = torch.cat(z_b_list)
        pos_b_cat = torch.cat(pos_b_list)

        h_a, q_a, mu_a, c6_a = self._encode_monomer_batch(z_a_cat, pos_a_cat, idx_a, charge_a_list)
        h_b, q_b, mu_b, c6_b = self._encode_monomer_batch(z_b_cat, pos_b_cat, idx_b, charge_b_list)

        # Build within-dimer atom pairs
        pair_a_parts: list[torch.Tensor] = []
        pair_b_parts: list[torch.Tensor] = []
        pair_dimer_parts: list[torch.Tensor] = []
        off_a = 0
        off_b = 0
        for i in range(n_batch):
            na = int(z_a_list[i].shape[0])
            nb = int(z_b_list[i].shape[0])
            ga = torch.arange(off_a, off_a + na, device=device)
            gb = torch.arange(off_b, off_b + nb, device=device)
            grid_a, grid_b = torch.meshgrid(ga, gb, indexing="ij")
            pair_a_parts.append(grid_a.reshape(-1))
            pair_b_parts.append(grid_b.reshape(-1))
            pair_dimer_parts.append(torch.full((na * nb,), i, dtype=torch.long, device=device))
            off_a += na
            off_b += nb

        pa = torch.cat(pair_a_parts)
        pb = torch.cat(pair_b_parts)
        pdim = torch.cat(pair_dimer_parts)

        diff = pos_b_cat[pb] - pos_a_cat[pa]
        dist = torch.linalg.norm(diff, dim=-1)
        d_safe = torch.clamp(dist, min=0.25)
        u_ab = diff / d_safe.unsqueeze(-1)
        cut = smooth_cutoff(dist, cutoff_a=self.cutoff_a, onset_a=self.cutoff_a - 2.0)

        rbf = radial_bessel_basis(dist, num_basis=16, cutoff_a=self.cutoff_a)
        dot_a = (mu_a[pa] * u_ab).sum(dim=-1, keepdim=True)
        dot_b = (mu_b[pb] * u_ab).sum(dim=-1, keepdim=True)
        dot_ab = (mu_a[pa] * mu_b[pb]).sum(dim=-1, keepdim=True)

        ha_p = h_a[pa]
        hb_p = h_b[pb]
        pair_feat = torch.cat([ha_p + hb_p, ha_p * hb_p, rbf, dot_a * dot_b, dot_a - dot_b, dot_ab], dim=-1)
        raw = self.pair_mlp(pair_feat)

        coulomb = COULOMB_KCAL_A_E2 * (q_a[pa] * q_b[pb]) * torch.erf(0.9 * d_safe) / d_safe
        elst = (coulomb + raw[:, 0] * torch.exp(-0.8 * d_safe)) * cut

        exch_amp = F.softplus(raw[:, 1]) + 0.5
        exch_decay = F.softplus(raw[:, 2]) + 1.2
        exch = exch_amp * torch.exp(-exch_decay * d_safe) * cut

        ind_amp = F.softplus(raw[:, 3])
        ind_decay = F.softplus(raw[:, 4]) + 0.7
        ind = -ind_amp * torch.exp(-ind_decay * d_safe) * cut

        c6_pair = torch.sqrt(c6_a[pa] * c6_b[pb]) * 30.0
        r0_6 = F.softplus(self.c6_damping).pow(6)
        disp = -(c6_pair / (d_safe.pow(6) + r0_6)) * cut

        pair_comp = torch.stack([elst, exch, ind, disp], dim=-1)
        out = torch.zeros((n_batch, 4), device=device, dtype=pair_comp.dtype)
        out.index_add_(0, pdim, pair_comp)
        return out


def per_dimer_weighted_loss(
    pred_components: torch.Tensor,
    target_components: torch.Tensor,
    *,
    floor_kcal: float = 1.0,
) -> torch.Tensor:
    """Energy-scale weighted L1/Huber loss so large charged dimers do not dominate (kcal/mol)."""
    scale = torch.clamp(torch.abs(target_components.sum(dim=-1, keepdim=True)), min=floor_kcal)
    rel_err = torch.abs(pred_components - target_components) / scale
    return rel_err.mean()
