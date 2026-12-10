"""Tests for the Phase 2 equivariant 8 A pocket GNN and ensemble."""

from __future__ import annotations

import numpy as np
import torch
from core.structure import AtomRecord, BondRecord, Structure
from core.typing import type_structure
from models.gnn.pocket_gnn import (
    PersistenceEnsemble,
    PocketPersistenceGNN,
    build_pocket_graph,
    collate_pocket_graphs,
    heteroscedastic_occupancy_loss,
)
from rules.engine import detect


def _sample_pocket() -> tuple:
    atoms = [
        AtomRecord(0, 1, "OD1", "O", "ASP", "A", 10, "", np.array([2.8, 0.0, 0.0]), 1.0, 0.0, "", -1, "protein"),
        AtomRecord(1, 2, "CG", "C", "ASP", "A", 10, "", np.array([3.9, 0.5, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(2, 3, "OG", "O", "SER", "A", 20, "", np.array([-2.9, 1.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(3, 4, "CB", "C", "SER", "A", 20, "", np.array([-4.1, 1.4, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(4, 5, "CA", "C", "GLY", "A", 99, "", np.array([25.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),  # outside 8 A
        AtomRecord(5, 6, "N1", "N", "LIG", "L", 1, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 1, "ligand"),
        AtomRecord(6, 7, "O1", "O", "LIG", "L", 1, "", np.array([-0.2, 1.3, 0.0]), 1.0, 0.0, "", 0, "ligand"),
    ]
    bonds = [BondRecord(5, 6, 1.0)]
    structure = Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture")
    typed = type_structure(structure)
    report = detect(typed, "candidates")
    return typed, report["contacts"]


def test_pocket_graph_radius_se3_invariance_and_cuda_step() -> None:
    torch.manual_seed(7)
    typed, contacts = _sample_pocket()
    graph = build_pocket_graph(typed, contacts, pocket_radius_a=8.0)
    assert graph.z.shape[0] == 6  # distant GLY A:99 excluded
    assert graph.contact_pairs.shape[0] == len(contacts)

    model = PocketPersistenceGNN(hidden_dim=24, vec_dim=4, num_layers=2)
    model.eval()
    out_ref = model(graph)

    # SE(3) rotation + translation leaves persistence invariant
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    from dataclasses import replace

    rot_graph = replace(graph, pos_a=graph.pos_a @ q.T + torch.tensor([4.0, -2.0, 1.5]))
    out_rot = model(rot_graph)
    assert torch.allclose(out_ref["occupancy"], out_rot["occupancy"], atol=1e-4)
    assert torch.allclose(out_ref["std"], out_rot["std"], atol=1e-4)

    # Ensemble & heteroscedastic loss (on CUDA with autocast if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_train = PocketPersistenceGNN(hidden_dim=24, vec_dim=4, num_layers=2).to(device)
    g_dev = replace(
        graph,
        z=graph.z.to(device),
        node_flags=graph.node_flags.to(device),
        is_ligand=graph.is_ligand.to(device),
        pos_a=graph.pos_a.to(device),
        edge_index=graph.edge_index.to(device),
        contact_pairs=graph.contact_pairs.to(device),
    )
    target = torch.ones(graph.contact_pairs.shape[0], device=device) * 0.8
    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        pred = model_train(g_dev)
        loss = heteroscedastic_occupancy_loss(pred["occupancy"], pred["log_var"], target)
    loss.backward()
    assert torch.isfinite(loss)

    ens = PersistenceEnsemble([model, PocketPersistenceGNN(hidden_dim=24, vec_dim=4, num_layers=2)])
    ens_out = ens.predict(graph)
    assert ens_out["occupancy"].shape == (len(contacts),)

    batched = collate_pocket_graphs([graph, rot_graph])
    out_bat = model(batched)
    n0 = graph.contact_pairs.shape[0]
    assert torch.allclose(out_bat["occupancy"][:n0], out_ref["occupancy"], atol=1e-5)
    assert torch.allclose(out_bat["occupancy"][n0:], out_rot["occupancy"], atol=1e-5)
