"""End-to-end Phase 4 ML complex scorer binding Phase 2 persistence + Phase 3 SAPT heads.

Coordinates are Angstrom, angles are degrees, energies are kcal/mol (negative =
attractive), and occupancies/uncertainties are dimensionless in [0, 1].
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from core.structure import TypedComplex
from labels.fragment import cut_contact_fragments
from rdkit import Chem

from models.energy.apnet_model import PairwiseSAPTEnergyModel
from models.energy.ensemble import SAPTEnergyEnsemble
from models.energy.typing import SAPTComponents
from models.fusion.fuse import (
    ContactPrediction,
    FusionConfig,
    fuse_report,
    load_fusion_config,
)
from models.gnn.pocket_gnn import PersistenceEnsemble, PocketGraph, PocketPersistenceGNN, build_pocket_graph
from models.lgbm.features import FEATURE_NAMES, extract_contact_features, mask_submission_geometry
from models.lgbm.train import PersistenceLGBMArtifacts, feature_matrix

_PT = Chem.GetPeriodicTable()
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Checkpoints are searched newest first. frozen_v2 holds the models retrained
# after the MISATO relabelling; the feature set changed with it, so the older
# frozen checkpoint expects names that `models.lgbm.features` no longer emits
# (`competing_donors_within_35a` rather than `competing_donors_within_3_5a`).
# Loading frozen in preference to frozen_v2 therefore raises a KeyError during
# scoring, which is why the newer directory is listed first.
# The submission directory holds only the persistence tree the paper evaluates,
# so loading it cannot blend a second head into the reported probability and
# cannot print a gas-phase energy. It is searched first for that reason.
_SUBMISSION_CKPT_DIR = _REPO_ROOT / "checkpoints" / "submission"
_FROZEN_V2_CKPT_DIR = _REPO_ROOT / "checkpoints" / "frozen_v2"
_FROZEN_CKPT_DIR = _REPO_ROOT / "checkpoints" / "frozen"
_FROZEN_CFG_PATH = _REPO_ROOT / "configs" / "fusion.yaml"
_DEFAULT_CKPT_DIR = _REPO_ROOT / "runs" / "pilot" / "checkpoints"


def _el_to_z(symbol: str) -> int:
    """Map element symbol to atomic number Z using RDKit periodic table."""
    clean = symbol.strip()
    if not clean:
        return 6
    norm = clean[0].upper() + clean[1:].lower()
    try:
        z = int(_PT.GetAtomicNumber(norm))
        return z if z > 0 else 6
    except Exception:
        return 6


def _graph_to(graph: PocketGraph, device: torch.device) -> PocketGraph:
    """Move a PocketGraph onto `device`."""
    return PocketGraph(
        z=graph.z.to(device),
        node_flags=graph.node_flags.to(device),
        is_ligand=graph.is_ligand.to(device),
        pos_a=graph.pos_a.to(device),
        edge_index=graph.edge_index.to(device),
        contact_pairs=graph.contact_pairs.to(device),
        contact_ids=graph.contact_ids,
    )


class MLScorer:
    """Callable `(TypedComplex, contact_report) -> scored_report` using trained ML checkpoints."""

    def __init__(
        self,
        *,
        lgbm: PersistenceLGBMArtifacts | None = None,
        gnn: PersistenceEnsemble | None = None,
        energy: SAPTEnergyEnsemble | None = None,
        config: FusionConfig | None = None,
        gnn_weight: float = 0.5,
        max_hops: int = 1,
        device: str | torch.device | None = None,
    ) -> None:
        self.lgbm = lgbm
        self.gnn = gnn
        self.energy = energy
        self.config = config or load_fusion_config()
        self.gnn_weight = float(max(0.0, min(1.0, gnn_weight)))
        self.max_hops = int(max_hops)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.gnn is not None:
            for model in self.gnn.models:
                model.to(self.device)
        if self.energy is not None:
            for em in self.energy.models:
                em.to(self.device)

    @classmethod
    def from_checkpoints(
        cls,
        checkpoints_dir: str | Path = _DEFAULT_CKPT_DIR,
        *,
        config_path: str | Path | None = None,
        gnn_weight: float | None = None,
        max_hops: int = 1,
        device: str | torch.device | None = None,
        persistence_only: bool = False,
    ) -> MLScorer:
        """Load Phase 2 LightGBM/GNN and Phase 3 SAPT ensemble checkpoints from disk."""
        root = Path(checkpoints_dir)
        lgbm: PersistenceLGBMArtifacts | None = None
        lgbm_path = root / "phase2_lgbm.pkl"
        if lgbm_path.is_file():
            with lgbm_path.open("rb") as handle:
                lgbm = pickle.load(handle)

        gnn: PersistenceEnsemble | None = None
        gnn_path = root / "phase2_gnn.pt"
        if gnn_path.is_file() and not persistence_only:
            blob = torch.load(gnn_path, map_location="cpu", weights_only=False)
            models: list[PocketPersistenceGNN] = []
            for state in blob["state_dicts"]:
                model = PocketPersistenceGNN(
                    hidden_dim=int(blob.get("hidden_dim", 48)),
                    vec_dim=int(blob.get("vec_dim", 8)),
                    num_layers=int(blob.get("num_layers", 3)),
                    num_radial=int(blob.get("num_radial", 16)),
                )
                model.load_state_dict(state)
                model.eval()
                models.append(model)
            gnn = PersistenceEnsemble(models)

        energy: SAPTEnergyEnsemble | None = None
        en_path = root / "phase3_energy_ens.pt"
        if en_path.is_file() and not persistence_only:
            blob = torch.load(en_path, map_location="cpu", weights_only=False)
            en_models: list[PairwiseSAPTEnergyModel] = []
            for state in blob["state_dicts"]:
                em = PairwiseSAPTEnergyModel(
                    hidden_dim=int(blob.get("hidden_dim", 48)),
                    vec_dim=int(blob.get("vec_dim", 8)),
                    num_layers=int(blob.get("num_layers", 2)),
                    num_radial=int(blob.get("num_radial", 16)),
                    cutoff_a=float(blob.get("cutoff_a", 8.0)),
                )
                em.load_state_dict(state)
                em.eval()
                en_models.append(em)
            energy = SAPTEnergyEnsemble(en_models, ood_std_kcal=float(blob.get("ood_std_kcal", 1.5)))

        cfg = load_fusion_config(config_path)
        return cls(
            lgbm=lgbm,
            gnn=gnn,
            energy=energy,
            config=cfg,
            gnn_weight=0.0 if persistence_only else (cfg.gnn_blend_weight if gnn_weight is None else gnn_weight),
            max_hops=max_hops,
            device=device,
        )

    @classmethod
    def try_default(cls, *, persistence_only: bool = False) -> MLScorer | None:
        """Return the submission model, then frozen_v2, frozen, or the pilot checkpoints."""
        ckpt_names = ("phase2_lgbm.pkl", "phase2_gnn.pt", "phase3_energy_ens.pt")
        frozen = (_SUBMISSION_CKPT_DIR, _FROZEN_V2_CKPT_DIR, _FROZEN_CKPT_DIR)
        for ckpt_dir in (*frozen, _DEFAULT_CKPT_DIR):
            if any((ckpt_dir / name).is_file() for name in ckpt_names):
                cfg = _FROZEN_CFG_PATH if (ckpt_dir in frozen and _FROZEN_CFG_PATH.is_file()) else None
                return cls.from_checkpoints(ckpt_dir, config_path=cfg, persistence_only=persistence_only)
        return None

    def __call__(self, typed: object, report: dict) -> dict:
        """Score every contact in a Phase 0 report and return a Phase 4 scored report."""
        if not isinstance(typed, TypedComplex):
            raise TypeError("typed must be a TypedComplex")
        contacts = list(report.get("contacts", []))
        if not contacts:
            return fuse_report(typed, report, {}, config=self.config)

        # 1. Persistence head (LightGBM + PocketPersistenceGNN blend)
        p_lgbm = np.full(len(contacts), 0.5, dtype=float)
        if self.lgbm is not None:
            rows = extract_contact_features(typed, report)
            names = self.lgbm.feature_names or FEATURE_NAMES
            x = feature_matrix(rows, names)
            # The same missing-value convention the model was trained under.
            # Skipped for a checkpoint whose columns do not carry per-type
            # indicators, because that older matrix was fitted without it.
            if any(name.startswith("type_") for name in names):
                kinds = np.array([str(contact.get("type", "")) for contact in contacts])
                x = mask_submission_geometry(x, kinds, tuple(names))
            p_lgbm = self.lgbm.predict_calibrated(x)

        gnn_by_id: dict[str, tuple[float, float]] = {}
        if self.gnn is not None:
            graph = build_pocket_graph(typed, contacts)
            if graph.contact_pairs.shape[0] > 0:
                res = self.gnn.predict(_graph_to(graph, self.device))
                occs = res["occupancy"].detach().cpu().numpy()
                stds = res["std"].detach().cpu().numpy()
                for cid, occ, std in zip(graph.contact_ids, occs, stds, strict=True):
                    gnn_by_id[str(cid)] = (float(occ), float(std))

        # 2. SAPT energy head (batched across contacts) + fusion
        sapt_by_idx: dict[int, tuple[SAPTComponents, bool]] = {}
        if self.energy is not None:
            za_l: list[torch.Tensor] = []
            pa_l: list[torch.Tensor] = []
            zb_l: list[torch.Tensor] = []
            pb_l: list[torch.Tensor] = []
            ca_l: list[float] = []
            cb_l: list[float] = []
            for contact in contacts:
                fp = cut_contact_fragments(typed.structure, contact, max_hops=self.max_hops)
                za_l.append(torch.tensor([_el_to_z(e) for e in fp.ligand.elements], dtype=torch.long, device=self.device))
                pa_l.append(torch.tensor(fp.ligand.coords, dtype=torch.float32, device=self.device))
                zb_l.append(torch.tensor([_el_to_z(e) for e in fp.protein.elements], dtype=torch.long, device=self.device))
                pb_l.append(torch.tensor(fp.protein.coords, dtype=torch.float32, device=self.device))
                ca_l.append(float(fp.ligand.formal_charge))
                cb_l.append(float(fp.protein.formal_charge))

            n_c = len(contacts)
            per_m_comps: list[np.ndarray] = []
            with torch.no_grad():
                for em in self.energy.models:
                    em.eval()
                    chunks: list[np.ndarray] = []
                    for start in range(0, n_c, 64):
                        end = min(n_c, start + 64)
                        ca_t = torch.tensor(ca_l[start:end], dtype=torch.float32, device=self.device)
                        cb_t = torch.tensor(cb_l[start:end], dtype=torch.float32, device=self.device)
                        out_b = em.forward_batch(
                            za_l[start:end],
                            pa_l[start:end],
                            zb_l[start:end],
                            pb_l[start:end],
                            ca_t,
                            cb_t,
                        )
                        chunks.append(out_b.detach().cpu().numpy())
                    per_m_comps.append(np.vstack(chunks))
            stack = np.stack(per_m_comps, axis=0)  # (M, N_c, 4)
            mean_c = stack.mean(axis=0)
            tot_std = stack.sum(axis=-1).std(axis=0) if stack.shape[0] > 1 else np.zeros(n_c)
            for idx in range(n_c):
                sc = SAPTComponents(
                    elst=float(mean_c[idx, 0]),
                    exch=float(mean_c[idx, 1]),
                    ind=float(mean_c[idx, 2]),
                    disp=float(mean_c[idx, 3]),
                )
                sapt_by_idx[idx] = (sc, bool(tot_std[idx] >= self.energy.ood_std_kcal))

        predictions: dict[str, ContactPrediction] = {}
        for idx, contact in enumerate(contacts):
            cid = str(contact["contact_id"])
            pl = float(p_lgbm[idx])
            if cid in gnn_by_id:
                pg, std = gnn_by_id[cid]
                if self.lgbm is not None:
                    pers = (1.0 - self.gnn_weight) * pl + self.gnn_weight * pg
                else:
                    pers = pg
                unc = std
            else:
                pers = pl
                unc = 0.0

            if idx in sapt_by_idx:
                sapt, en_ood = sapt_by_idx[idx]
                report_energy = True
            else:
                sapt = SAPTComponents(elst=0.0, exch=0.0, ind=0.0, disp=0.0)
                en_ood = False
                report_energy = False

            ood_flag = bool(report_energy and (en_ood or (unc >= self.config.uncertainty_ood_threshold)))
            predictions[cid] = ContactPrediction(
                persistence=max(0.0, min(1.0, pers)),
                uncertainty=max(0.0, unc),
                sapt=sapt,
                ood=ood_flag,
                report_energy=report_energy,
            )

        return fuse_report(typed, report, predictions, config=self.config)
