# Licence allowlist

The code written for PosePersist is released under the PolyForm Noncommercial
License 1.0.0. See LICENSE.md. Academic use is free, including use by educational
institutions and public research organizations. Commercial use is not granted.
Files that carry their own licence notice keep that licence.

Only items marked Allowed may be imported, downloaded, or trained on.
Pin versions at each release and re-check licences, because licences can change.
This list is not legal advice. The tables below are third-party items. They
are not the licence of PosePersist.

## Allowed packages (shipped or imported)

| Package | Version pin (Phase 0) | Licence | Condition for commercial use |
| --- | --- | --- | --- |
| RDKit (incl. CoordGen) | conda-forge current in env `iaml` | BSD-3 | Keep notice |
| Biotite | conda-forge current in env `iaml` | BSD-3 | Keep notice |
| hydride | PyPI current in env `iaml` | BSD-3 | Keep notice |
| NumPy, SciPy, pandas, pyarrow | conda-forge current in env `iaml` | BSD / Apache 2.0 | Keep notice |
| gemmi | conda-forge current in env `iaml` | MPL-2.0 | Publish source only of gemmi files you modify |
| PyYAML | conda-forge current in env `iaml` | MIT | Keep notice |
| jsonschema | conda-forge current in env `iaml` | MIT | Keep notice |
| ProLIF (benchmark only) | conda-forge current in env `iaml` | Apache 2.0 | Keep notice + NOTICE file. Import only from bench/ and tests |
| MDAnalysis | 2.11 (pulled in by ProLIF; must be >= 2.8) | LGPL-2.1 | Imported only because ProLIF imports it. Not used for trajectory analysis in Phase 0 |
| PROPKA 3 | via pdb2pqr | LGPL-2.1 | Use unmodified as a library; users must be able to replace it |
| pdb2pqr | conda-forge current in env `iaml` | BSD-3 | Keep notice |
| pytest, ruff, mypy | conda-forge current in env `iaml` | MIT | Dev tools, keep notice |
| h5py | conda-forge current in env `iaml` | BSD-3 | Keep notice. Reads MISATO HDF5 only |
| Matplotlib | conda-forge current in env `iaml` | BSD-style | Keep notice. Phase 1 split and energy plots only |
| Pillow | 13.0.0 (conda-forge in env `iaml`) | MIT-CMU | Keep notice. Used by Matplotlib to write the 400 dpi TIFF and JPEG manuscript figures; https://python-pillow.github.io/ |
| PyTorch | 2.14.1+cu130 (PyTorch cu130 index in env `iaml`) | BSD-3 | Keep notice; https://pytorch.org/ |
| PyTorch Geometric | 2.8.1 (PyPI in env `iaml`) | MIT | Keep notice; https://pyg.org/ |
| e3nn | 0.6.0 (PyPI in env `iaml`) | MIT | Keep notice; https://e3nn.org/ |
| LightGBM | 4.7.0 (conda-forge in env `iaml`) | MIT | Keep notice; https://lightgbm.readthedocs.io/ |
| SHAP | 0.51.0 (conda-forge in env `iaml`) | MIT | Keep notice; https://shap.readthedocs.io/ |
| scikit-learn | 1.9.1 (conda-forge in env `iaml`) | BSD-3 | Keep notice; https://scikit-learn.org/ |
| PySide6 | 6.12.1 (conda-forge in env `iaml`) | LGPL-3.0 | Dynamic linking only; users must be able to swap Qt libraries; ship licence text; https://doc.qt.io/qtforpython-6/ |
| PyVista / pyvistaqt / VTK | 0.49.3 / 0.14.1 / 9.7.2 (conda-forge in env `iaml`) | MIT / BSD-3 | Keep notice; https://docs.pyvista.org/ |

## Allowed data

| Dataset | Licence | Use |
| --- | --- | --- |
| PDB / Chemical Component Dictionary | CC0 | Structures, sequences, and ligand bond orders |
| PoseBusters (Zenodo 8278563) | CC BY 4.0 | Frozen external benchmark. No affinity values |
| MISATO (Zenodo 7711953) | CC BY 4.0 | MD trajectories, QM tables, and structures. Never affinity values |
| PLINDER 2024-06/v2 | Apache-2.0 code; structures are PDB CC0 | Index, sequences, and complexes. Skip BindingDB and ChEMBL affinity columns |
| DES370K (Zenodo 5676266) and DES5M (Zenodo 5706001) | DESRES BSD-style licence | SAPT and reference energies in kcal/mol. Keep the copyright notice. No endorsement use |

## Allowed code copied into this repository

| Source | Version pin | Licence | Condition for commercial use |
| --- | --- | --- | --- |
| MISATO code maps (`atoms_residue_map`, `atoms_type_map`, `atoms_name_map`) | github.com/t7morgen/misato-dataset, branch `master`, retrieved 2026-12-05 | LGPL-2.1 | Lookup tables transcribed into `core/misato_codes.py`, which carries the LGPL-2.1 notice and is replaceable by the user. Transcribed values only, no MISATO source code. Reviewed and accepted by the project owner on 2026-12-05 as a deliberate widening of licence exposure. See NOTICE.md. Source: https://github.com/t7morgen/misato-dataset |

## Allowed tools used offline only (never bundled)

| Tool | Licence | Use |
| --- | --- | --- |
| MMseqs2 | GPLv3 | External binary only, invoked from `data/splits/`. Never imported, copied, or shipped |
| Psi4 | LGPL-3.0 | 1.11 in env `iaml`; generate own SAPT0 labels offline; https://psicode.org/ |
| OpenMM | MIT + LGPL-2.1 | 8.6.1 in env `iaml`; MD validation and transfer checks offline; https://openmm.org/ |
| AutoDock Vina | Apache-2.0 | 1.1.2 external binary at `C:\Tools\vina\vina_1.1.2.exe`; docked poses for Phase 4 check B |
| AmberTools | GPL and LGPL mix, components differ | 26.0 in the WSL environment `md-studio-final`; `antechamber` and `sqm` run as external programs to parameterise one ligand (GAFF2, AM1-BCC) for the independent OpenMM validation. Never imported, copied, or shipped, and the output is coordinate and parameter data rather than code. https://ambermd.org/AmberTools.php. ADDED AFTER FIRST USE on 2026-12-07; flagged for owner ratification |
| Open Babel | GPL-2.0 | 3.2.1 in the WSL environment `md-studio-final`; `obabel` runs as an external program for one SDF to MOL2 conversion inside a third-party MD pipeline that lives outside this repository. Never imported, copied, or shipped, and no Open Babel code enters this package. ADDED AFTER FIRST USE on 2026-12-07; flagged for owner ratification, and it supersedes the Excluded entry below |
| pdbfixer | MIT | 1.12 in the WSL environment `md-studio-final`; adds missing heavy atoms before solvation in the independent OpenMM validation |
| mdtraj | LGPL-2.1 | 1.11.1 in the WSL environment `md-studio-final`; reads one finished trajectory and writes its coordinates to a NumPy archive. Never imported by this package |

## Excluded

| Item | Reason |
| --- | --- |
| PLIP | GPLv2: published numeric thresholds only, never import or copy |
| Arpeggio | GPL |
| Open Babel | GPL-2.0, and never imported or copied. It is invoked as an external program by the third-party MD pipeline used for the independent validation, so it also appears in the offline-tools table above with its ratification still open |
| AP-Net code and weights | No licence found for code or weights |
| Splinter dataset | Licence not confirmed |
| PDBbind, BindingDB, ChEMBL, and any affinity values | Not used. Contacts are graded without affinity |
| BIOVIA Discovery Studio | Proprietary: published or dialog-reported threshold values only, never its files or output as training data |
