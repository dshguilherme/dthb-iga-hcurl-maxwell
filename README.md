# H(curl) Diversified Isogeometric Exterior Calculus on Branched Cell-Component Posets

> **Verified v2.0.0 Archive:** Zenodo DOI [`10.5281/zenodo.25169127`](https://doi.org/10.5281/zenodo.25169127) (Concept DOI [`10.5281/zenodo.25136152`](https://doi.org/10.5281/zenodo.25136152), updated 2026-12-13).


Reproducibility code, symbolic SymPy verification, and asset-generation suite for the manuscript:

> **H(curl) Diversified Isogeometric Exterior Calculus and Spurious-Mode-Free Maxwell Eigenproblems on Branched Cell-Component Posets**
> Guilherme Henrique da Silva, Arcanjo Lenzi (Universidade Federal de Santa Catarina, UFSC)

## Directory Layout

- `scripts/`:
  - `kernels/`: Standalone vendored numerical kernels (`dthb.py`, `exact_graph.py`, `p2_complex.py`, repaired `p3_complex_3d.py`, and `verify_h1_consnk_4geometries.py`, `verify_thm2_hanging_and_source.py`, `verify_thm3b_cmr_head_to_head.py`) imported by the benchmark scripts.
  - `verify_maxwell_sympy.py`: Symbolic SymPy verification of trimmed Curry--Schoenberg identities, 2D/3D cochain exactness, Green integration-by-parts pairings, 3D $\operatorname{div}(\nabla\times)=0$ normal-derivative reduction ($k_{\max}=p-1$), U-notch block-diagonal no-go vs. coupled cochain CMR, and discrete DtN AM--GM escape exponents.
  - `bench1_complex_yjunction.py` -- `bench5_3d_baffled_cavity.py`: Deterministic benchmark suites covering Slit-Quotient exactness, 4-geometry + multilevel $L=1$ spurious-mode-free Maxwell eigenproblems, 3D $2{:}1$ hanging-face bounds, 2D $\mu$-jump PDE convergence, indefinite mixed time-harmonic sources, coupled cochain homotopy CMR extensions, and 3D Dual $\mathbf{H}$-field baffled cavities.
  - `run_3d_sweep.py` & `ingest_colab_3d_sweep.py`: Local CPU 3D Primal-$\mathbf{E}$ spectral and sliver sweep ($\delta/h \in [10^{-6}, 0.5]$) generating `results/p10_maxwell_3d_sweep.json`, `generated/colab_macros.tex`, and `figs/fig5_colab_3d_a100_sweep.pdf`.
  - `build_paper10_assets.py`: Generates `generated/macros.tex`, `generated/tables/tab1..tab6.tex`, and `figs/fig1..fig4.pdf` from benchmark JSON outputs.
  - `make_graphical_abstract.py`: Generates `graphical_abstract.{png,pdf}`.
- `generated/`: Cached benchmark JSON artifacts, LaTeX number macros, and generated tables.
- `results/`: 3D sweep JSON artifact (`p10_maxwell_3d_sweep.json`).
- `audit_arma/audit_hygiene.py`: Manuscript hygiene, macro consistency, and D84 voice check.

## Quick Verification

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 scripts/verify_maxwell_sympy.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 scripts/bench1_complex_yjunction.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 scripts/bench5_3d_baffled_cavity.py
python3 scripts/build_paper10_assets.py
```

Running all five benchmarks (`bench1` through `bench5`) regenerates `generated/bench*_results.json` deterministically using `numpy` and `scipy>=1.11,<1.17` (pinning `scipy<1.17` reproduces the exact ill-conditioned broken ablation residual in `bench3`, while all well-conditioned stabilized and mixed results agree across `scipy` versions).
