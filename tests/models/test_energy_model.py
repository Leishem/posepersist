"""Physics-constraint tests for the equivariant SAPT energy model and Psi4 SAPT0 helper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from labels.fragment import Fragment, FragmentPair
from labels.sapt_psi4 import run_sapt0, sapt_cache_key
from models.energy.apnet_model import PairwiseSAPTEnergyModel, per_dimer_weighted_loss


def _water_like_dimer(shift_a: float = 3.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return atomic numbers and Angstrom coordinates for two 3-atom monomers."""
    z_a = torch.tensor([8, 1, 1], dtype=torch.long)
    pos_a = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=torch.float32)
    z_b = torch.tensor([8, 1, 1], dtype=torch.long)
    pos_b = torch.tensor([[shift_a, 0.0, 0.0], [shift_a + 0.96, 0.2, 0.0], [shift_a - 0.24, -0.93, 0.0]], dtype=torch.float32)
    return z_a, pos_a, z_b, pos_b


def test_pair_sum_cutoff_and_charge_conservation() -> None:
    torch.manual_seed(7)
    model = PairwiseSAPTEnergyModel(hidden_dim=24, vec_dim=4, num_layers=2)
    z_a, pos_a, z_b, pos_b = _water_like_dimer(shift_a=3.0)
    out = model(z_a, pos_a, z_b, pos_b, charge_a=0.0, charge_b=-1.0)

    pairs = out["pair_components"]
    assert pairs.shape == (3, 3, 4)
    assert torch.allclose(pairs.sum(dim=(0, 1)), out["components"], atol=1e-5)
    assert torch.allclose(out["components"].sum(), out["total"], atol=1e-5)

    # Formal charges conserved to float precision
    _, q_a, _, _ = model.encoder(z_a, pos_a, total_charge=0.0)
    _, q_b, _, _ = model.encoder(z_b, pos_b, total_charge=-1.0)
    assert abs(float(q_a.sum().detach()) - 0.0) < 1e-5
    assert abs(float(q_b.sum().detach()) - (-1.0)) < 1e-5

    # Beyond 8.0 A cutoff every pair component is strictly zero
    _, _, _, pos_far = _water_like_dimer(shift_a=11.0)
    out_far = model(z_a, pos_a, z_b, pos_far)
    assert torch.allclose(out_far["pair_components"], torch.zeros_like(out_far["pair_components"]), atol=1e-7)
    assert abs(float(out_far["total"].detach())) < 1e-7


def test_se3_rotation_and_translation_invariance() -> None:
    torch.manual_seed(11)
    model = PairwiseSAPTEnergyModel(hidden_dim=24, vec_dim=4, num_layers=2)
    model.eval()
    z_a, pos_a, z_b, pos_b = _water_like_dimer(shift_a=3.2)

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    shift = torch.tensor([5.0, -3.2, 7.1])

    out_ref = model(z_a, pos_a, z_b, pos_b)
    out_rot = model(z_a, pos_a @ q.T + shift, z_b, pos_b @ q.T + shift)
    assert torch.allclose(out_ref["components"], out_rot["components"], atol=1e-4)


def test_smooth_radial_scan_and_training_step() -> None:
    torch.manual_seed(7)
    model = PairwiseSAPTEnergyModel(hidden_dim=24, vec_dim=4, num_layers=2)
    z_a = torch.tensor([6], dtype=torch.long)
    z_b = torch.tensor([6], dtype=torch.long)
    pos_a = torch.zeros((1, 3), dtype=torch.float32)

    exch_vals = []
    disp_vals = []
    ind_vals = []
    for r in np.linspace(2.0, 8.5, 14):
        pos_b = torch.tensor([[float(r), 0.0, 0.0]], dtype=torch.float32)
        comp = model(z_a, pos_a, z_b, pos_b)["components"]
        exch_vals.append(float(comp[1]))
        ind_vals.append(float(comp[2]))
        disp_vals.append(float(comp[3]))

    # Repulsive exchange >= 0 and monotonically decreasing; attractive disp <= 0
    assert exch_vals[0] > exch_vals[4] >= exch_vals[-1] == 0.0
    assert disp_vals[0] < 0.0 and disp_vals[-1] == 0.0
    assert all(v <= 0.0 for v in ind_vals)

    # Backward step + CUDA check if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    za, pa, zb, pb = (t.to(device) for t in _water_like_dimer(3.0))
    pred = model(za, pa, zb, pb)["components"].unsqueeze(0)
    target = torch.tensor([[-5.0, 3.0, -1.0, -1.5]], device=device)
    loss = per_dimer_weighted_loss(pred, target)
    loss.backward()
    assert torch.isfinite(loss)


def test_psi4_sapt0_runs_and_caches(tmp_path: Path) -> None:
    lig = Fragment(
        elements=("O", "H", "H"),
        coords=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=float),
        formal_charge=0,
        smiles="O",
        source_atom_indices=(0, 1, 2),
    )
    prot = Fragment(
        elements=("O", "H", "H"),
        coords=np.array([[2.9, 0.0, 0.0], [3.86, 0.0, 0.0], [2.66, 0.93, 0.0]], dtype=float),
        formal_charge=0,
        smiles="O",
        source_atom_indices=(3, 4, 5),
    )
    pair = FragmentPair(ligand=lig, protein=prot, chemistry_hash="water_dimer_test")
    key = sapt_cache_key(pair, "jun-cc-pvdz", "1.11")
    assert len(key) == 24

    res1 = run_sapt0(pair, basis="jun-cc-pvdz", cache_dir=tmp_path, memory="2 GB", threads=2)
    res2 = run_sapt0(pair, basis="jun-cc-pvdz", cache_dir=tmp_path, memory="2 GB", threads=2)
    assert res1 == res2
    assert (tmp_path / f"{res1['cache_key']}.json").is_file()
    assert res1["units"] == "kcal/mol"
    assert float(res1["sapt_all"]) < 0.0
