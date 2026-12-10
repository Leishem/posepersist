"""Equivariant 8 A pocket GNN for MD persistence and heteroscedastic uncertainty.

Coordinates are Angstrom. Outputs are persistence probability in [0, 1] and
epistemic/aleatoric uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from core.structure import AtomRecord, TypedComplex
from e3nn import o3
from scipy.spatial import cKDTree

from models.energy.apnet_model import radial_bessel_basis

_ELEMENT_Z: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "CL": 17,
    "BR": 35,
    "I": 53,
    "ZN": 30,
    "MG": 12,
    "FE": 26,
    "CA": 20,
    "MN": 25,
    "CU": 29,
}

_FLAG_VOCAB: tuple[str, ...] = (
    "hbd",
    "hba",
    "cation",
    "anion",
    "aromatic",
    "pi",
    "hydrophobic",
    "halogen_donor",
    "metal",
    "polarized_ch",
)


@dataclass(frozen=True)
class PocketGraph:
    """8.0 A pocket graph around the ligand ready for PocketPersistenceGNN.

    `pos_a` has shape `(N_nodes, 3)` in Angstrom.
    """

    z: torch.Tensor
    node_flags: torch.Tensor
    is_ligand: torch.Tensor
    pos_a: torch.Tensor
    edge_index: torch.Tensor
    contact_pairs: torch.Tensor
    contact_ids: tuple[str, ...]


def collate_pocket_graphs(graphs: list[PocketGraph]) -> PocketGraph:
    """Pack disjoint `PocketGraph`s into a single disjoint graph for batched GNN forward."""
    if len(graphs) == 1:
        return graphs[0]
    zs, flags, is_ligs, poss, edges, pairs, cids = [], [], [], [], [], [], []
    node_off = 0
    for g in graphs:
        n = int(g.z.shape[0])
        zs.append(g.z)
        flags.append(g.node_flags)
        is_ligs.append(g.is_ligand)
        poss.append(g.pos_a)
        if g.edge_index.numel() > 0:
            edges.append(g.edge_index + node_off)
        if g.contact_pairs.numel() > 0:
            pairs.append(g.contact_pairs + node_off)
        cids.extend(g.contact_ids)
        node_off += n
    dev = graphs[0].z.device
    return PocketGraph(
        z=torch.cat(zs, dim=0),
        node_flags=torch.cat(flags, dim=0),
        is_ligand=torch.cat(is_ligs, dim=0),
        pos_a=torch.cat(poss, dim=0),
        edge_index=torch.cat(edges, dim=1) if edges else torch.zeros((2, 0), dtype=torch.long, device=dev),
        contact_pairs=torch.cat(pairs, dim=0) if pairs else torch.zeros((0, 2), dtype=torch.long, device=dev),
        contact_ids=tuple(cids),
    )


def build_pocket_graph(
    typed: TypedComplex,
    contacts: list[dict],
    *,
    pocket_radius_a: float = 8.0,
    edge_cutoff_a: float = 5.0,
) -> PocketGraph:
    """Extract heavy atoms within `pocket_radius_a` (Angstrom) of any ligand atom."""
    atoms = typed.structure.atoms
    lig_heavy = [a for a in atoms if a.role == "ligand" and a.element.upper() != "H"]
    other_heavy = [a for a in atoms if a.role != "ligand" and a.element.upper() != "H"]
    if not lig_heavy:
        raise ValueError("complex contains no ligand heavy atoms")

    lig_coords = np.vstack([a.coord for a in lig_heavy])
    selected: list[AtomRecord] = list(lig_heavy)
    if other_heavy:
        other_coords = np.vstack([a.coord for a in other_heavy])
        tree = cKDTree(lig_coords)
        dists, _ = tree.query(other_coords, k=1)
        for atom, dist in zip(other_heavy, dists, strict=True):
            if float(dist) <= pocket_radius_a:
                selected.append(atom)

    # Ensure every contacted heavy atom is present even if just past pocket_radius_a
    by_idx = {a.index: a for a in atoms}
    selected_set = {a.index for a in selected}
    for c in contacts:
        for group in ("ligand_atoms", "protein_atoms"):
            for item in c.get(group, []):
                idx = int(item["index"])
                rec = by_idx.get(idx)
                if rec is not None and rec.element.upper() != "H" and idx not in selected_set:
                    selected.append(rec)
                    selected_set.add(idx)

    node_by_struct = {a.index: i for i, a in enumerate(selected)}
    z = torch.tensor([_ELEMENT_Z.get(a.element.upper(), 6) for a in selected], dtype=torch.long)
    flags = torch.zeros((len(selected), len(_FLAG_VOCAB)), dtype=torch.float32)
    for i, atom in enumerate(selected):
        for f_idx, fname in enumerate(_FLAG_VOCAB):
            if fname in atom.flags:
                flags[i, f_idx] = 1.0
    is_lig = torch.tensor([1.0 if a.role == "ligand" else 0.0 for a in selected], dtype=torch.float32)
    pos_a = torch.tensor(np.vstack([a.coord for a in selected]), dtype=torch.float32)

    # Spatial radius graph
    diff = pos_a.unsqueeze(1) - pos_a.unsqueeze(0)
    dist = torch.linalg.norm(diff, dim=-1)
    src, dst = torch.where((dist > 1e-4) & (dist <= edge_cutoff_a))
    edge_index = torch.stack([src, dst], dim=0)

    # Map each contact to a `(lig_node, prot_node)` pair
    pair_list: list[tuple[int, int]] = []
    cid_list: list[str] = []
    for c in contacts:
        l_node = next((node_by_struct[int(a["index"])] for a in c.get("ligand_atoms", []) if int(a["index"]) in node_by_struct), None)
        p_node = next((node_by_struct[int(a["index"])] for a in c.get("protein_atoms", []) if int(a["index"]) in node_by_struct), None)
        if l_node is not None and p_node is not None:
            pair_list.append((l_node, p_node))
            cid_list.append(str(c.get("contact_id", "")))

    contact_pairs = torch.tensor(pair_list, dtype=torch.long) if pair_list else torch.zeros((0, 2), dtype=torch.long)
    return PocketGraph(
        z=z,
        node_flags=flags,
        is_ligand=is_lig,
        pos_a=pos_a,
        edge_index=edge_index,
        contact_pairs=contact_pairs,
        contact_ids=tuple(cid_list),
    )


class _PocketEquivariantLayer(nn.Module):
    """One e3nn message-passing block on the 8.0 A pocket graph."""

    def __init__(self, hidden_dim: int, vec_dim: int, num_radial: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.irreps_in = o3.Irreps(f"{hidden_dim}x0e + {vec_dim}x1o")
        self.irreps_sh = o3.Irreps("1x0e + 1x1o")
        self.irreps_out = o3.Irreps(f"{hidden_dim}x0e + {vec_dim}x1o")
        self.tp = o3.FullyConnectedTensorProduct(self.irreps_in, self.irreps_sh, self.irreps_out, shared_weights=False)
        self.weight_net = nn.Sequential(nn.Linear(num_radial, 64), nn.SiLU(), nn.Linear(64, self.tp.weight_numel))
        self.self_lin = o3.Linear(self.irreps_in, self.irreps_out)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, feat: torch.Tensor, pos_a: torch.Tensor, edge_index: torch.Tensor, cutoff_a: float = 5.0) -> torch.Tensor:
        """Update node irreps. `pos_a` is Angstrom."""
        if edge_index.numel() == 0:
            return feat
        src, dst = edge_index[0], edge_index[1]
        rel = pos_a[src] - pos_a[dst]
        dist = torch.linalg.norm(rel, dim=-1)
        sh = o3.spherical_harmonics(self.irreps_sh, rel, normalize=True, normalization="component")
        rbf = radial_bessel_basis(dist, num_basis=self.weight_net[0].in_features, cutoff_a=cutoff_a)
        msg = self.tp(feat[src], sh, self.weight_net(rbf))

        agg = torch.zeros(feat.shape[0], feat.shape[1], device=msg.device, dtype=msg.dtype)
        agg.index_add_(0, dst, msg)
        deg = torch.zeros(feat.shape[0], device=msg.device, dtype=msg.dtype)
        deg.index_add_(0, dst, torch.ones(dst.shape[0], device=msg.device, dtype=msg.dtype))
        out = self.self_lin(feat).to(msg.dtype) + agg / torch.clamp(deg, min=1.0).unsqueeze(-1)
        scalars = F.silu(self.norm(out[:, : self.hidden_dim]))
        vectors = out[:, self.hidden_dim :].to(scalars.dtype)
        return torch.cat([scalars, vectors], dim=-1)


class PocketPersistenceGNN(nn.Module):
    """E(3)-equivariant edge-level GNN predicting MD occupancy and heteroscedastic log-var.

    Inputs: `PocketGraph` (coordinates in Angstrom).
    Outputs: `occupancy` in `[0, 1]` and `log_var` per candidate contact pair.
    """

    def __init__(
        self,
        *,
        max_z: int = 100,
        hidden_dim: int = 48,
        vec_dim: int = 8,
        num_layers: int = 3,
        num_radial: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vec_dim = vec_dim
        self.z_emb = nn.Embedding(max_z + 1, hidden_dim // 2)
        self.meta_proj = nn.Linear(len(_FLAG_VOCAB) + 1, hidden_dim - (hidden_dim // 2))
        self.layers = nn.ModuleList([_PocketEquivariantLayer(hidden_dim, vec_dim, num_radial) for _ in range(num_layers)])
        self.vec_proj = o3.Linear(o3.Irreps(f"{vec_dim}x1o"), o3.Irreps("2x1o"))

        edge_in = 2 * hidden_dim + num_radial + 3  # h_l, h_p, rbf, 3 rotation-invariant vector dots
        self.edge_head = nn.Sequential(
            nn.Linear(edge_in, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 2),  # [logit_occupancy, log_var]
        )

    def forward(self, graph: PocketGraph) -> dict[str, torch.Tensor]:
        """Predict per-contact occupancy probability and heteroscedastic log-variance."""
        z_feat = self.z_emb(torch.clamp(graph.z, min=0, max=self.z_emb.num_embeddings - 1))
        meta = torch.cat([graph.node_flags, graph.is_ligand.unsqueeze(-1)], dim=-1)
        scalars = torch.cat([z_feat, self.meta_proj(meta)], dim=-1)
        vectors = torch.zeros((graph.z.shape[0], self.vec_dim * 3), device=graph.pos_a.device, dtype=graph.pos_a.dtype)
        feat = torch.cat([scalars, vectors], dim=-1)

        for layer in self.layers:
            feat = layer(feat, graph.pos_a, graph.edge_index)

        h = feat[:, : self.hidden_dim]
        v = self.vec_proj(feat[:, self.hidden_dim :]).reshape(-1, 2, 3)

        if graph.contact_pairs.numel() == 0:
            empty = torch.zeros(0, device=graph.pos_a.device, dtype=graph.pos_a.dtype)
            return {"logit": empty, "occupancy": empty, "log_var": empty, "std": empty}

        li = graph.contact_pairs[:, 0]
        pi = graph.contact_pairs[:, 1]
        rel = graph.pos_a[pi] - graph.pos_a[li]
        dist = torch.linalg.norm(rel, dim=-1)
        unit_rel = rel / torch.clamp(dist, min=1e-4).unsqueeze(-1)
        rbf = radial_bessel_basis(dist, num_basis=16, cutoff_a=8.0)

        # Rotation-invariant scalars from equivariant 1o vectors
        vl = v[li, 0]
        vp = v[pi, 0]
        dot_l = (vl * unit_rel).sum(dim=-1, keepdim=True)
        dot_p = (vp * unit_rel).sum(dim=-1, keepdim=True)
        dot_lp = (vl * vp).sum(dim=-1, keepdim=True)

        edge_feat = torch.cat([h[li], h[pi], rbf, dot_l, dot_p, dot_lp], dim=-1)
        out = self.edge_head(edge_feat)
        logit = out[:, 0]
        log_var = torch.clamp(out[:, 1], min=-8.0, max=4.0)
        occupancy = torch.sigmoid(logit)
        std = torch.exp(0.5 * log_var)
        return {"logit": logit, "occupancy": occupancy, "log_var": log_var, "std": std}


def heteroscedastic_occupancy_loss(
    pred_occupancy: torch.Tensor,
    log_var: torch.Tensor,
    target_occupancy: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL on occupancy targets in [0, 1]. Dimensionless."""
    inv_var = torch.exp(-log_var)
    sq_err = (pred_occupancy - target_occupancy).pow(2)
    return 0.5 * torch.mean(inv_var * sq_err + log_var + math.log(2.0 * math.pi))


class PersistenceEnsemble:
    """Deep ensemble of `PocketPersistenceGNN` models for calibrated mean and uncertainty."""

    def __init__(self, models: list[PocketPersistenceGNN]) -> None:
        self.models = models

    @torch.no_grad()
    def predict(self, graph: PocketGraph) -> dict[str, torch.Tensor]:
        """Return ensemble mean occupancy and total predictive std (dimensionless)."""
        occs = []
        vars_ = []
        for model in self.models:
            model.eval()
            out = model(graph)
            occs.append(out["occupancy"])
            vars_.append(torch.exp(out["log_var"]))
        occ_stack = torch.stack(occs, dim=0)
        mean_occ = occ_stack.mean(dim=0)
        epistemic_var = occ_stack.var(dim=0, unbiased=False) if len(self.models) > 1 else torch.zeros_like(mean_occ)
        aleatoric_var = torch.stack(vars_, dim=0).mean(dim=0)
        total_std = torch.sqrt(epistemic_var + aleatoric_var)
        return {"occupancy": mean_occ, "epistemic_std": torch.sqrt(epistemic_var), "std": total_std}
