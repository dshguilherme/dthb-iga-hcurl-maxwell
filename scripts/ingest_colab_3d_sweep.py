#!/usr/bin/env python3
"""Ingest local CPU 3D Maxwell sweep into macros and Figure 5 for Paper 10."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
SWEEP_PATH = PAPER_DIR / "results" / "p10_maxwell_3d_sweep.json"
MACROS_OUT = PAPER_DIR / "generated" / "colab_macros.tex"
FIG_OUT = PAPER_DIR / "figs" / "fig5_colab_3d_a100_sweep.pdf"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from ledger_helper import log_paper10_run


def sci_tex(val: float, sig: int = 2) -> str:
    if val == 0.0:
        return r"\ensuremath{0}"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(mant, sig) >= 10.0:
        mant /= 10.0
        exp += 1
    return rf"\ensuremath{{{mant:.{sig}f} \times 10^{{{exp}}}}}"


def main() -> None:
    data = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    spec = data["spectral_results"]
    sliv = data["sliver_results"]

    full_div = [r for r in spec if r["config"] == "A_full_septum" and r["diversified"] and not r.get("skipped")]
    full_uns = [r for r in spec if r["config"] == "A_full_septum" and not r["diversified"] and not r.get("skipped")]

    max_d_res = max(max(r["d1d0_inf"], r["d2d1_inf"]) for r in spec if not r.get("skipped"))
    leak_div_min = min(r["cross_baffle_leakage_ratio"] for r in full_div)
    leak_div_max = max(r["cross_baffle_leakage_ratio"] for r in full_div)
    leak_uns_min = min(r["cross_baffle_leakage_ratio"] for r in full_uns)
    leak_uns_max = max(r["cross_baffle_leakage_ratio"] for r in full_uns)

    fine_p2 = [r for r in full_div if r["mesh"] == [6, 4, 3] and r["p"] == 2][0]
    fine_p2_eig0 = fine_p2["first_12_nonzero_eigs"][0]
    fine_p2_ref0 = fine_p2["analytical_12_eigs"][0]
    fine_p2_err0_pct = 100.0 * fine_p2["rel_eig_errors"][0]

    # Sliver sweep peak blowup at delta/h = 1e-6 (xb=0.50000025 for p=2, xb=0.4000002 for p=1)
    p2_sliv_0 = [r for r in sliv if r["p"] == 2 and abs(r["delta_h"] - 1e-6) < 1e-12 and r["gamma_g"] == 0.0][0]
    p2_sliv_01 = [r for r in sliv if r["p"] == 2 and abs(r["delta_h"] - 1e-6) < 1e-12 and r["gamma_g"] == 0.01][0]
    p2_sliv_1 = [r for r in sliv if r["p"] == 2 and abs(r["delta_h"] - 1e-6) < 1e-12 and r["gamma_g"] == 0.1][0]
    p1_sliv_0 = [r for r in sliv if r["p"] == 1 and abs(r["delta_h"] - 1e-6) < 1e-12 and r["gamma_g"] == 0.0][0]
    p1_sliv_1 = [r for r in sliv if r["p"] == 1 and abs(r["delta_h"] - 1e-6) < 1e-12 and r["gamma_g"] == 0.1][0]

    rk = log_paper10_run(
        case_id="cpu_3d_sweep",
        params={"backend": data.get("backend", "CPU"), "n_spectral": len(spec), "n_sliver": len(sliv)},
        metrics={
            "wall_s": data["wall_s"],
            "max_complex_res": max_d_res,
            "leak_div_min": leak_div_min,
            "leak_div_max": leak_div_max,
            "leak_uns_min": leak_uns_min,
            "leak_uns_max": leak_uns_max,
            "fine_p2_eig0": fine_p2_eig0,
            "fine_p2_ref0": fine_p2_ref0,
            "fine_p2_err0_pct": fine_p2_err0_pct,
            "p2_sliv_raw": p2_sliv_0["cond_m1_stab"],
            "p2_sliv_g01": p2_sliv_01["cond_m1_stab"],
            "p2_sliv_g1": p2_sliv_1["cond_m1_stab"],
            "p2_sliv_eig0": p2_sliv_01["first_12_nonzero_eigs"][0],
            "p2_sliv_err0_pct": 100.0 * p2_sliv_01["rel_eig_errors"][0],
            "p1_sliv_raw": p1_sliv_0["cond_m1_stab"],
            "p1_sliv_g1": p1_sliv_1["cond_m1_stab"],
        },
        script_path=Path(__file__).resolve(),
        extra_input_files=(SWEEP_PATH,),
    )

    macros = [
        f"% Auto-generated from local CPU 3D Maxwell sweep (run_key={rk[:12]}).",
        rf"\newcommand{{\valColabMaxWallS}}{{\ensuremath{{{data['wall_s']:.2f}}}}}",
        rf"\newcommand{{\valColabSpecCount}}{{\ensuremath{{{len(spec)}}}}}",
        rf"\newcommand{{\valColabSlivCount}}{{\ensuremath{{{len(sliv)}}}}}",
        rf"\newcommand{{\valColabComplexRes}}{{{sci_tex(max_d_res, 1)}}}",
        rf"\newcommand{{\valColabLeakDivMin}}{{{sci_tex(leak_div_min, 2)}}}",
        rf"\newcommand{{\valColabLeakDivMax}}{{{sci_tex(leak_div_max, 2)}}}",
        rf"\newcommand{{\valColabLeakUnsMinPct}}{{\ensuremath{{{100.0 * leak_uns_min:.2f}\%}}}}",
        rf"\newcommand{{\valColabLeakUnsMaxPct}}{{\ensuremath{{{100.0 * leak_uns_max:.1f}\%}}}}",
        rf"\newcommand{{\valColabFinePTwoEig}}{{\ensuremath{{{fine_p2_eig0:.4f}}}}}",
        rf"\newcommand{{\valColabFinePTwoRef}}{{\ensuremath{{{fine_p2_ref0:.4f}}}}}",
        rf"\newcommand{{\valColabFinePTwoErrPct}}{{\ensuremath{{{fine_p2_err0_pct:.2f}\%}}}}",
        rf"\newcommand{{\valColabFinePTwoZeros}}{{\ensuremath{{{fine_p2['dim_v0_int']}}}}}",
        rf"\newcommand{{\valColabPTwoSlivRaw}}{{{sci_tex(p2_sliv_0['cond_m1_stab'], 2)}}}",
        rf"\newcommand{{\valColabPTwoSlivGZeroOne}}{{{sci_tex(p2_sliv_01['cond_m1_stab'], 2)}}}",
        rf"\newcommand{{\valColabPTwoSlivGOne}}{{{sci_tex(p2_sliv_1['cond_m1_stab'], 2)}}}",
        rf"\newcommand{{\valColabPTwoSlivEig}}{{\ensuremath{{{p2_sliv_01['first_12_nonzero_eigs'][0]:.4f}}}}}",
        rf"\newcommand{{\valColabPTwoSlivErrPct}}{{\ensuremath{{{100.0 * p2_sliv_01['rel_eig_errors'][0]:.2f}\%}}}}",
        rf"\newcommand{{\valColabPOneSlivRaw}}{{{sci_tex(p1_sliv_0['cond_m1_stab'], 2)}}}",
        rf"\newcommand{{\valColabPOneSlivGOne}}{{{sci_tex(p1_sliv_1['cond_m1_stab'], 2)}}}",
    ]
    MACROS_OUT.write_text("\n".join(macros) + "\n", encoding="utf-8")

    # Build clean two-panel Knaflic-decluttered figure
    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))

    # Panel (a): Cross-baffle leakage across 6 mesh/degree configurations (Full Septum x=0.42)
    ax = axes[0]
    labels = [f"${r['mesh'][0]}{{\\times}}{r['mesh'][1]}{{\\times}}{r['mesh'][2]}$\n$p={r['p']}$" for r in full_div]
    x = np.arange(len(labels))
    w = 0.34
    div_vals = [max(r["cross_baffle_leakage_ratio"], 1e-16) for r in full_div]
    uns_vals = [r["cross_baffle_leakage_ratio"] for r in full_uns]
    ax.bar(x - w / 2, div_vals, width=w, color="#059669", label="Diversified D-THB")
    ax.bar(x + w / 2, uns_vals, width=w, color="#dc2626", label="Unsplit basis")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 5.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Cross-baffle $L^2$ leakage ratio")
    ax.set_title("(a) 3D septum isolation across grids & degrees")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel (b): Sliver conditioning sweep (p=2 on 4x3x3, delta/h = 1e-6 .. 0.5)
    ax = axes[1]
    p2_s = [r for r in sliv if r["p"] == 2]
    styles = [
        (0.0, "#64748b", "--", "x", r"Unstabilized ($\gamma_g = 0$)"),
        (0.001, "#b45309", ":", "^", r"$\beta_M = 10^{-3},\,\gamma_c=5\times 10^{-3}$"),
        (0.01, "#2563eb", "-", "o", r"$\beta_M = 10^{-2},\,\gamma_c=5\times 10^{-2}$"),
        (0.1, "#059669", "-", "s", r"$\beta_M = 10^{-1},\,\gamma_c=5\times 10^{-1}$"),
    ]
    for gg, col, ls, mk, lbl in styles:
        sub = sorted([r for r in p2_s if r["gamma_g"] == gg], key=lambda t: t["delta_h"])
        dh = [r["delta_h"] for r in sub]
        conds = [r["cond_m1_stab"] for r in sub]
        ax.loglog(dh, conds, color=col, ls=ls, marker=mk, lw=1.7, markersize=4.8, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel(r"Normalized baffle sliver offset $\delta / h$")
    ax.set_ylabel(r"Mass-system condition number $\kappa(M_1 + \beta_M J_1)$")
    ax.set_title(r"(b) 3D sliver conditioning sweep ($p=2$, $4{\times}3{\times}3$)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_OUT)
    plt.close(fig)
    print(f"Wrote {MACROS_OUT} and {FIG_OUT} (run_key={rk[:12]})")


if __name__ == "__main__":
    main()
