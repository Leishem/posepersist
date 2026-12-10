"""Ensemble OOD detector and uncertainty estimator for PairwiseSAPTEnergyModel.

Energies and ensemble disagreements are in kcal/mol.
"""

from __future__ import annotations

import torch

from models.energy.apnet_model import PairwiseSAPTEnergyModel
from models.energy.typing import SAPTComponents


class SAPTEnergyEnsemble:
    """Deep ensemble of `PairwiseSAPTEnergyModel` instances for OOD detection."""

    def __init__(self, models: list[PairwiseSAPTEnergyModel], *, ood_std_kcal: float = 1.5) -> None:
        if not models:
            raise ValueError("ensemble requires at least one model")
        self.models = models
        self.ood_std_kcal = float(ood_std_kcal)

    @torch.no_grad()
    def predict(
        self,
        z_a: torch.Tensor,
        pos_a: torch.Tensor,
        z_b: torch.Tensor,
        pos_b: torch.Tensor,
        *,
        charge_a: float = 0.0,
        charge_b: float = 0.0,
    ) -> dict[str, object]:
        """Predict ensemble mean SAPT components (kcal/mol), std, and OOD flag."""
        comps = []
        totals = []
        for model in self.models:
            model.eval()
            out = model(z_a, pos_a, z_b, pos_b, charge_a=charge_a, charge_b=charge_b)
            comps.append(out["components"])
            totals.append(out["total"])
        comp_stack = torch.stack(comps, dim=0)
        tot_stack = torch.stack(totals, dim=0)
        mean_comp = comp_stack.mean(dim=0)
        std_total = float(tot_stack.std(dim=0, unbiased=False)) if len(self.models) > 1 else 0.0
        sapt = SAPTComponents(
            elst=float(mean_comp[0]),
            exch=float(mean_comp[1]),
            ind=float(mean_comp[2]),
            disp=float(mean_comp[3]),
        )
        return {
            "sapt": sapt,
            "uncertainty_kcal_mol": round(std_total, 4),
            "ood": bool(std_total >= self.ood_std_kcal),
        }
