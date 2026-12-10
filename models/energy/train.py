"""Training and radial-scan verification helpers for PairwiseSAPTEnergyModel.

Coordinates are Angstrom. Energies are kcal/mol (negative = attractive).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from models.energy.apnet_model import PairwiseSAPTEnergyModel, per_dimer_weighted_loss


@dataclass(frozen=True)
class DimerSample:
    """One dimer configuration ready for energy model training/evaluation."""

    z_a: torch.Tensor
    pos_a: torch.Tensor
    z_b: torch.Tensor
    pos_b: torch.Tensor
    charge_a: float
    charge_b: float
    target_components: torch.Tensor  # [elst, exch, ind, disp] in kcal/mol


def train_energy_epoch(
    model: PairwiseSAPTEnergyModel,
    samples: list[DimerSample],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device | str = "cpu",
) -> float:
    """Run one training epoch over dimer samples using per-dimer weighted loss (kcal/mol)."""
    model.train()
    dev = torch.device(device)
    total_loss = 0.0
    for item in samples:
        optimizer.zero_grad(set_to_none=True)
        out = model(
            item.z_a.to(dev),
            item.pos_a.to(dev),
            item.z_b.to(dev),
            item.pos_b.to(dev),
            charge_a=item.charge_a,
            charge_b=item.charge_b,
        )
        loss = per_dimer_weighted_loss(out["components"].unsqueeze(0), item.target_components.to(dev).unsqueeze(0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.detach())
    return total_loss / max(1, len(samples))


@torch.no_grad()
def evaluate_dimer_mae(
    model: PairwiseSAPTEnergyModel,
    samples: list[DimerSample],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Return total and per-component MAE in kcal/mol."""
    model.eval()
    dev = torch.device(device)
    comp_errs: list[np.ndarray] = []
    tot_errs: list[float] = []
    for item in samples:
        out = model(
            item.z_a.to(dev),
            item.pos_a.to(dev),
            item.z_b.to(dev),
            item.pos_b.to(dev),
            charge_a=item.charge_a,
            charge_b=item.charge_b,
        )
        pred = out["components"].detach().cpu().numpy()
        targ = item.target_components.detach().cpu().numpy()
        comp_errs.append(np.abs(pred - targ))
        tot_errs.append(float(abs(pred.sum() - targ.sum())))
    if not comp_errs:
        return {"total_mae": 0.0, "elst_mae": 0.0, "exch_mae": 0.0, "ind_mae": 0.0, "disp_mae": 0.0}
    mat = np.vstack(comp_errs)
    return {
        "total_mae": float(np.mean(tot_errs)),
        "elst_mae": float(np.mean(mat[:, 0])),
        "exch_mae": float(np.mean(mat[:, 1])),
        "ind_mae": float(np.mean(mat[:, 2])),
        "disp_mae": float(np.mean(mat[:, 3])),
    }


@torch.no_grad()
def check_radial_smoothness(
    model: PairwiseSAPTEnergyModel,
    z_a: torch.Tensor,
    pos_a: torch.Tensor,
    z_b: torch.Tensor,
    pos_b: torch.Tensor,
    *,
    shifts_a: np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, object]:
    """Scan monomer B along the inter-centroid axis and verify smooth decay to 0 at 8 A."""
    model.eval()
    dev = torch.device(device)
    grid = shifts_a if shifts_a is not None else np.linspace(1.8, 10.5, 32)
    ca = pos_a.mean(dim=0)
    cb = pos_b.mean(dim=0)
    axis = cb - ca
    norm = float(torch.linalg.norm(axis))
    unit = axis / norm if norm > 1e-6 else torch.tensor([1.0, 0.0, 0.0], dtype=pos_a.dtype)
    pos_b_centered = pos_b - cb

    totals: list[float] = []
    min_pair_dists: list[float] = []
    for d in grid:
        pb = pos_b_centered + ca + float(d) * unit
        dmat = torch.cdist(pos_a.to(dev), pb.to(dev))
        min_pair_dists.append(float(dmat.min().cpu()))
        out = model(z_a.to(dev), pos_a.to(dev), z_b.to(dev), pb.to(dev))
        totals.append(float(out["total"].detach().cpu()))

    arr = np.asarray(totals, dtype=float)
    min_arr = np.asarray(min_pair_dists, dtype=float)
    second_diff = np.diff(arr, n=2) if len(arr) >= 3 else np.zeros(0)
    max_curv = float(np.max(np.abs(second_diff))) if second_diff.size else 0.0
    far_mask = min_arr >= model.cutoff_a
    far_zero = bool(np.all(np.abs(arr[far_mask]) < 1e-5)) if np.any(far_mask) else True
    return {"distances_a": grid.tolist(), "totals_kcal_mol": totals, "max_second_diff": max_curv, "far_zero": far_zero}
