# Third-party notices

Phase 0 uses the following Allowed packages. Keep this file with any distribution.

- RDKit, BSD-3, https://www.rdkit.org/
- Biotite, BSD-3, https://www.biotite-python.org/
- hydride, BSD-3, https://github.com/biotite-dev/hydride
- NumPy, BSD-3, https://numpy.org/
- SciPy, BSD-3, https://scipy.org/
- pandas, BSD-3, https://pandas.pydata.org/
- pyarrow, Apache-2.0, https://arrow.apache.org/
- gemmi, MPL-2.0, https://github.com/project-gemmi/gemmi
- PyYAML, MIT, https://pyyaml.org/
- jsonschema, MIT, https://github.com/python-jsonschema/jsonschema
- pytest, ruff, mypy, MIT
- pdb2pqr, BSD-3, https://github.com/Electrostatics/pdb2pqr
- PROPKA 3, LGPL-2.1, used unmodified as a library when the user installs it
- ProLIF, Apache-2.0, benchmark comparison only, https://github.com/chemosim-lab/ProLIF
- MDAnalysis 2.11, LGPL-2.1, imported by ProLIF during the benchmark only, https://www.mdanalysis.org/

Geometric thresholds are taken from the scientific literature cited in
`rules/presets/*.yaml`. PLIP source code is not included.

- h5py, BSD-3, https://www.h5py.org/
- Matplotlib, BSD-style, https://matplotlib.org/
- Pillow 13.0.0, MIT-CMU, https://python-pillow.github.io/
- PyTorch 2.14.1+cu130, BSD-3, https://pytorch.org/
- PyTorch Geometric 2.8.1, MIT, https://pyg.org/
- e3nn 0.6.0, MIT, https://e3nn.org/
- LightGBM 4.7.0, MIT, https://lightgbm.readthedocs.io/
- SHAP 0.51.0, MIT, https://shap.readthedocs.io/
- scikit-learn 1.9.1, BSD-3, https://scikit-learn.org/
- PySide6 6.12.1, LGPL-3.0, https://doc.qt.io/qtforpython-6/
- PyVista 0.49.3 and pyvistaqt 0.14.1 (with VTK 9.7.2), MIT / BSD-3, https://docs.pyvista.org/
- OpenMM 8.6.1 (offline validation tool), MIT / LGPL-2.1, https://openmm.org/
- Psi4 1.11 (offline SAPT0 labeler), LGPL-3.0, https://psicode.org/
- AutoDock Vina 1.1.2 (offline docking tool), Apache-2.0, https://vina.scripps.edu/
- AmberTools 26.0 (offline ligand parameterisation for the independent validation), GPL and LGPL mix, https://ambermd.org/AmberTools.php
- pdbfixer 1.12 (offline structure repair for the independent validation), MIT, https://github.com/openmm/pdbfixer
- mdtraj 1.11.1 (offline trajectory reader for the independent validation), LGPL-2.1, https://mdtraj.org/

PoseBusters structures are CC BY 4.0 (Buttenschoen, Morris, and Deane, Zenodo record 8278563).
MISATO trajectories and QM tables are CC BY 4.0 (Siebenmorgen et al., Zenodo record 7711953).
The MISATO atom, residue, and atom-name code tables transcribed into `core/misato_codes.py`
come from the MISATO code repository (https://github.com/t7morgen/misato-dataset), which is
licensed under the GNU Lesser General Public License, version 2.1 (MISATO Copyright (C) 2023).
Only the lookup values are reproduced; no MISATO source code is included. That module is a
separate, self-contained file and may be replaced by the user with an equivalent table, which
is the condition LGPL-2.1 attaches to this use. A copy of the LGPL-2.1 text is in
licenses/LGPL-2.1.txt.
Affinity values from MISATO, PDBbind, BindingDB, and ChEMBL are not loaded.
PLINDER 2024-06/v2 annotations are Apache-2.0 (Durairaj et al.). System structures are PDB entries (CC0).
DES370K and DES5M are used under the DESRES data licence (Copyright 2020, D. E. Shaw Research).
The copyright notice shipped in each archive is kept with the files. The DESRES name is not used to endorse this project.
PDB entries and the Chemical Component Dictionary are CC0.
MMseqs2 release 20-ae60e, when the split script calls it, is an external GPLv3 program installed outside this repository. Its source is not included here.
Open Babel 3.2.1 is an external GPL-2.0 program installed outside this repository. It is never imported or copied by this package. One SDF to MOL2 conversion inside the third-party molecular dynamics pipeline used for the independent validation calls it, and only coordinate data crosses back. Its source is not included here. AmberTools 26.0 is likewise an external program, run for ligand parameterisation only, and its source is not included here.
