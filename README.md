# Au2(dppm)2 photocatalysis: TRXL and TR-XAS analysis code

Python code and processed data used to analyze the time-resolved X-ray liquidography (TRXL) and time-resolved X-ray
absorption spectroscopy (TR-XAS) data of the [Au2(dppm)2]2+-photocatalyzed C–Br bond activation reported in
*"Direct Structural Evidence for a Catalyst–Substrate Preassociation Mechanism in Dinuclear Gold Photocatalysis"*.

The TRXL difference signals are modeled with the Debye scattering equation (solute term) plus a solvent heating
term, and fitted by least squares with [iminuit](https://github.com/scikit-hep/iminuit), either at a single time delay
(100 ps structural analysis) or globally over all time delays with a kinetic model (global fitting analysis, GFA).

## Repository structure

```
trxl/                         TRXL analysis
  form_factor.py              atomic form factors (Waasmaier–Kirfel) used in the GFA
  global_fit/catalyst_only/   GFA of the catalyst-only solution (excited state -> ground state)
  global_fit/reaction_mixture/GFA of the reaction mixture (PC -> I1rxn -> I2rxn -> PC)
  fit_100ps.py                100 ps structural analysis of the reaction mixture (three models)
  fit_ligand_contribution.py  100 ps fit of the catalyst-only solution with Au–P pairs
  svd.py                      singular value decomposition
  processing/                 image integration and difference-curve processing (reference only, see below)
trxas/
  xas_analyzer.py             normalization and averaging of TR-XAS energy scans
examples/                     scripts that reproduce the figures and tables of the article
data/trxl/                    processed TRXL difference curves and solvent heating signals
data/trxas/                   raw TR-XAS energy scans (100 ps analysis)
```

## Installation

```
git clone <repository URL>
cd au2dppm2-trxl
pip install -r requirements.txt
```

The scripts in `trxl/processing/` additionally need the packages in `requirements-processing.txt`.

## Running the examples

Each example is run from the repository root, for example `python examples/fig2_catalyst_only_gfa.py`.
Results are printed and plotted; text output is written to `examples/output/`.

| Script | Reproduces |
|---|---|
| `examples/fig2_catalyst_only_gfa.py` | Fig. 2, Extended Data Fig. 1, Extended Data Table 1 (GFA, catalyst-only solution) |
| `examples/fig3c_100ps_models.py` | Fig. 3c, Extended Data Table 2 (100 ps structural models a–c, reaction mixture) |
| `examples/fig4_reaction_mixture_gfa.py` | Fig. 4, Extended Data Fig. 2, Extended Data Table 3 (GFA, reaction mixture, Br retained in I2rxn) |
| `examples/edfig4_br_dissociation_gfa.py` | Extended Data Fig. 4 (GFA with Br dissociated from I2rxn) |
| `examples/edfig3_svd.py` | Extended Data Fig. 3 (SVD of the reaction-mixture data) |
| `examples/edfig5b_trxas.py` | Extended Data Fig. 5b (TR-XAS difference spectra at 100 ps) |
| `examples/suppfig11_au_p_contribution.py` | Supplementary Fig. 11, Supplementary Table 1 (Au–P contribution) |

Run each GFA example in a separate Python process: the parameter lists of the GFA classes are class attributes.
The GFA results can depend on the initial parameter values; the examples start from the values used in the article.

## Data

`data/trxl/`
- `q.npy`: scattering vector q (Å⁻¹).
- `catalyst_only/`, `reaction_mixture/`: difference scattering curves ΔS(q, t) averaged over runs
  (`{t}_avg_diff.npy`) and their standard errors (`{t}_stderr_diff.npy`); `{t}` is the time delay in ns.
- `heating_p.npy`, `heating_t.npy`: solvent heating signals measured with ferrocene in the same solvent
  (see Methods of the article).

`data/trxas/`: raw energy scans (`*.dat`) and scan logs (`*.log`) recorded at beamline NW14A (KEK PF).
`catalyst_only/` holds files with the prefix `Au`, and `reaction_mixture/` holds files with the prefix `Au_subst_base`
(catalyst, substrate and DIPEA). The time delays of each run are read from its log files.

## Data processing (reference only)

`trxl/processing/` contains the scripts used to go from the 2D detector images to the averaged difference curves:
azimuthal integration (`integrate_images.py`, `integrate_run.py`), shot-by-shot difference curves with outlier
screening (`shot_difference.py`), and merging of runs (`merge_runs.py`). The raw detector images are not included,
so these scripts are provided for reference; their paths and run settings must be set before use.

## Citation

The associated article is currently under review. Citation information will be added here upon publication.

## License

This code is released under the MIT License (see `LICENSE`).
