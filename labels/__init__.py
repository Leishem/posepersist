"""MD persistence symmetry helpers and Phase 3/4 fragment cutting.

Coordinates are Angstrom. No machine learning training happens here.
"""

from labels.fragment import Fragment, FragmentPair, cut_contact_fragments
from labels.persistence import (
    ContactPersistenceLabel,
    TrajectoryPersistenceSummary,
    align_prepared_trajectory,
    half_trajectory_pearson_r,
    label_trajectory_persistence,
    ligand_rmsd_trajectory,
)
from labels.sapt_psi4 import run_sapt0, sapt_cache_key
from labels.symmetry import (
    PROTEIN_SYMMETRY_GROUPS,
    equivalent_protein_indices,
    ligand_symmetry_groups,
    min_symmetric_distance,
)

__all__ = [
    "ContactPersistenceLabel",
    "Fragment",
    "FragmentPair",
    "PROTEIN_SYMMETRY_GROUPS",
    "TrajectoryPersistenceSummary",
    "align_prepared_trajectory",
    "cut_contact_fragments",
    "equivalent_protein_indices",
    "half_trajectory_pearson_r",
    "label_trajectory_persistence",
    "ligand_rmsd_trajectory",
    "ligand_symmetry_groups",
    "min_symmetric_distance",
    "run_sapt0",
    "sapt_cache_key",
]
