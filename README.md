# PosePersist

PosePersist reads one protein-ligand structure and shows the probability that each contact is still present for at least half of an 8 ns window of molecular dynamics.

![PosePersist window on PDB 4EY7 chain A with ligand E20.](docs/tutorial/images/window_default.png)

The walkthrough below is also in [`TUTORIAL.md`](TUTORIAL.md).

This program reads one protein-ligand structure, finds geometric contacts, and places a probability next to each contact. The probability is the model's forecast that the contact is still present for at least half of an 8 ns window of molecular dynamics, starting from the coordinates you opened. Eight nanoseconds is the window the MISATO training labels cover: MISATO simulated each complex for 10 ns, discarded the first 2 ns as equilibration, and stored the remaining 8 ns. The line under the window states the limit in the program's own words:

> Persistence is the forecast probability that a contact present in this pose survives at least half of an 8 ns window of molecular dynamics, the window the MISATO training labels cover. It is not a binding affinity and it is not a measurement.

Distances are Angstrom. The kind of distance depends on the contact. A hydrogen bond is reported as the hydrogen-to-acceptor distance. A pi-pi stack is reported as the distance between ring centroids.

The walkthrough uses PDB 4EY7 chain A, human acetylcholinesterase with donepezil. The ligand residue name is E20. Hydrogens are already in the file. The same file is `examples/4EY7_chainA_hydrogen.pdb` in this copy. In the full working tree it is also stored as `data/raw/user/4EY7_hydrogen.pdb`.

Run the commands below from the directory that contains `cli.py`, `gui/`, and `checkpoints/`.

## 1. Installation

The steps below were checked from a fresh clone in a new environment on Windows with Python 3.11. They use conda for the environment and pip for the packages.

```
git clone https://github.com/Leishem/posepersist.git
cd posepersist
conda create -n iaml python=3.11 pip -y
conda activate iaml
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
pip install lightgbm e3nn shap scikit-learn PySide6 pyvista pyvistaqt vtk pillow pytest
```

The `torch` line installs the CPU build, which is all the scorer needs. For a GPU build, take the install command for your machine from https://pytorch.org instead.

`pip install -e .` installs the libraries listed in `pyproject.toml`. The last line adds the packages that the window and the scorer import and that `pyproject.toml` does not name.

Check the installation from the `posepersist` folder:

```
python -m pytest -k "not psi4"
```

On a fresh install this reports 66 passed and 2 skipped. The deselected test calls Psi4, which is used only to build SAPT training labels. The window and the scorer do not need it.

Run every command below from the `posepersist` folder, as `python -m cli ...` and `python -m gui.widget ...`.

The figures in this README were made with these versions:

| Package | Version used |
| --- | --- |
| NumPy | 2.3.5 |
| SciPy | 1.17.1 |
| RDKit | 2026.09.3 |
| gemmi | 0.7.5 |
| biotite | 1.6.0 |
| hydride | 1.2.3 |
| LightGBM | 4.7.0 |
| PyTorch | 2.14.1 |
| PySide6 | 6.12.1 |
| PyVista | 0.49.3 |
| VTK | 9.7.2 |

## 2. Open the example

```
python -m gui.widget examples/4EY7_chainA_hydrogen.pdb --ligand E20
```

The status line reads `Loading ML models...`, then `Scoring...`, then `Ready (23 contacts)`. The model file is `checkpoints/submission/phase2_lgbm.pkl`. If that file is missing, the diagram still draws and the Persist column is blank. `--no-ml` skips the model on purpose.

With no file on the command line, the window looks for `data/raw/pdb20/3ptb.pdb` and the ligand BEN. That file is not part of the GitHub copy, so pass the example path above.

![Window on PDB 4EY7 chain A with ligand E20. Preset strict, view ml, group conventional. Six contacts are drawn.](docs/tutorial/images/window_default.png)

The opening controls, and the ones used for every figure here, are:

- Preset: `strict`
- View: `ml`
- Show: `conventional`
- Show weak, Show vdW, Show hydrophobic, and Show water: all clear

On this file the strict preset finds 23 contacts: 16 hydrophobic, 1 pi-alkyl, 2 pi-pi parallel, 1 hydrogen bond, and 3 pi-sigma. The conventional group draws the hydrogen bond, the two pi-pi stacks, and the three pi-sigma contacts. The 16 hydrophobic contacts and the pi-alkyl contact stay hidden until Show hydrophobic is checked.

The table on the right:

| Residue | Type | Dist (A) | Persist |
| --- | --- | --- | --- |
| A:86 TRP | Pi-pi parallel | 3.89 | 0.45 |
| A:286 TRP | Pi-pi parallel | 3.82 | 0.68 |
| A:295 PHE | Hydrogen bond | 1.91 | 0.18 |
| A:338 PHE | Pi-sigma | 3.03 | Unvalidated |
| A:341 TYR | Pi-sigma | 2.50 | Unvalidated |
| A:341 TYR | Pi-sigma | 2.94 | Unvalidated |

Click a column header to sort. The Persist value is rounded to two decimal places in the table.

`Unvalidated` is printed for steric clash, for pi-sigma, and for a protein-ligand covalent bond. Steric clash and pi-sigma do not have enough persistent examples in the test set for a within-type score. A covalent bond is drawn and left unscored. The other rows are probabilities from the gradient-boosted tree.

## 3. Read one contact

Click the PHE295 hydrogen-bond row. The detail panel and the 2D highlight follow the row.

![The PHE295 hydrogen bond selected. The detail panel reports persistence 0.176.](docs/tutorial/images/window_detail.png)

The detail panel reads:

```
Contact: hbond-1 | Hydrogen bond
Residue: A:295 PHE | Distance: 1.91 A
Persistence (8 ns MD window from this pose): 0.176
```

0.176 is the same probability the table shows as 0.18. Clicking a residue disc in the 2D diagram selects the same row.

## 4. Controls

**Open structure.** Reads PDB, mmCIF, or an SDF ligand beside a PDB. The ligand box fills with residue names found in the file. Press Enter or pick a name to score that ligand.

**Preset.** Chooses the geometric cutoffs and scores again. `strict` is the opening choice. `plip_like` and `ds_compat` are wider. `candidates` is wider again. `ds_compat` is the widest of the three named presets.

**View.** `ml` is the opening choice. `ds_compat` keeps contacts that carry the Discovery Studio preset flag.

**Show weak.** Adds contacts in the weak group, including C-H...O.

**Show vdW.** Adds generic van der Waals contacts. They are off at the start because a pocket contains hundreds of them.

**Show hydrophobic.** Adds hydrophobic, alkyl, and pi-alkyl pairs. On this file that is the 16 hydrophobic contacts and the one pi-alkyl contact. Where a residue already has a pi-pi stack, those extra lines are the atom pairs inside that stack, and the 3D view keeps one line.

**Show.** The group menu. `conventional` keeps hydrogen bonds, salt bridges, halogen and metal contacts, and pi stacks. Pi-alkyl, hydrophobic contacts, van der Waals, and C-H...O sit in `weak`. Clashes stay hidden until the group is `unfavorable` or `all`.

**Show water.** Adds water bridges and contacts to water. This example has no water contacts in the opening view.

**Preferences.** Font, colour, line size, residue style, and background. The 3D view has its own distance-label switch, on by default.

**Type.** Limits the table to one contact type. The picture is unchanged.

## 5. Save from the window

The four buttons under the table:

- **Save image.** Asks for the view (2D diagram, 3D view, or both), the format (PNG, PDF, SVG, or TIFF), and the resolution (150, 300, or 600 dpi). The opening resolution is 600 dpi. SVG is the 2D diagram. A 3D view requested as SVG is written as PNG. The drawing uses the filters that are on at that moment.
- **PyMOL.** Writes a `.pml` script. It loads the structure, shows the protein as a cartoon and the ligand as sticks, and adds a distance object for every detected contact, including contacts the window is not drawing.
- **CSV.** Writes one row per detected contact, with the distance in Angstrom and the persistence probability. On this file that is 23 rows, not the 6 drawn in the picture. The energy columns are empty: this checkpoint does not compute an interaction energy.
- **Save Layout.** Writes the dragged 2D disc positions as JSON so a later session can put the residue circles back.

## 6. Command line

Detection only, strict preset, JSON report:

```
python -m cli detect examples/4EY7_chainA_hydrogen.pdb --ligand E20 --out 4ey7_contacts.json
```

Detection, scoring, and the same picture the window saves:

```
python -m cli score examples/4EY7_chainA_hydrogen.pdb --ligand E20 --out 4ey7_scored.json --png 4ey7.png --svg 4ey7.svg --pml 4ey7.pml
```

`score` defaults to the strict preset and to `checkpoints/submission`. Both commands exit 0 on the example. The scored JSON has 23 contacts. Its energy note reads `No interaction energy was computed for this report.` A missing `phase2_lgbm.pkl` makes `score` exit 1 and name the directory it looked in.

The saved 2D figure uses the window's opening filters, so it draws the same six contacts:

![Saved 2D diagram for ligand E20. Hydrogen bond in blue, pi-pi parallel in indigo, pi-sigma in purple. Distances in Angstrom.](docs/tutorial/images/diagram_2d.png)

The 3D view of those six contacts:

![3D view of the same six contacts, with distance labels.](docs/tutorial/images/view_3d.png)

Useful flags:

- `--preset plip_like`, `--preset ds_compat`, or `--preset candidates` to change the cutoff set.
- `--checkpoints` to point at another directory that contains `phase2_lgbm.pkl`.
- `--no-prep` to skip preparation. Leave it off for this example.
- `--no-propka` to skip PROPKA. The command line uses PROPKA at pH 7.4 unless this flag is set. The window prepares the structure without PROPKA. On this example both paths find the same 23 contacts and draw the same six.

## 7. What this copy contains

The scorer, the rule engine, the window, the tests, the strict-preset checkpoint `checkpoints/submission/phase2_lgbm.pkl`, the chemical component dictionary under `data/ccd/`, and this example. Training matrices, trajectory archives, and the manuscript are not in the tool copy. PosePersist's own code is released under the PolyForm Noncommercial License 1.0.0 (see [`LICENSE.md`](LICENSE.md)). Academic use is free. Commercial use is not granted. Licences for the packages it uses are listed in `LICENSES_ALLOWLIST.md` and credited in `NOTICE.md`.
