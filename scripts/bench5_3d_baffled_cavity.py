"""Paper 10 Benchmark 5: 3D Dual H-Field Maxwell Eigenproblem on Baffled Cavities (Full Separating vs Partial Shifted Baffle)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import linalg, sparse

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
KERNELS_DIR = SCRIPTS_DIR / "kernels"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ledger_helper import log_paper10_run
import kernels.p3_complex_3d as p3
import kernels.verify_h1_consnk_4geometries as g4


def solve_3d_dual_h(
    baffles,
    nx: int,
    ny: int,
    nz: int,
    p: int,
    diversified: bool = True,
    gamma_c: float = 0.05,
    beta_M: float = 0.01,
    compute_leakage: bool = False,
) -> Dict[str, Any]:
    """Assemble and solve 3D Dual H-field curl-curl eigenproblem:
    ((D1)^T (M2 + gamma_c J_2) D1) H = w^2 (M1 + beta_M J_1) H.
    """
    h = 1.0 / nx
    pos = p3.build_baffled_box_poset_3d((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), baffles, nx, ny, nz, 0)
    cpx = p3.build_dthb_complex_3d(pos, p, [list(range(len(pos.levels[0].vertices)))], diversified=diversified)
    betti = cpx.verify_complex_and_betti()

    M1_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V1x, cpx.V1y, cpx.V1z)])
    M2_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V2x, cpx.V2y, cpx.V2z)])
    J1_sp = sparse.block_diag([
        p3.assemble_full_face_ghost_3d(s, 1.0, l2_scale=True, cut_only=True)
        for s in (cpx.V1x, cpx.V1y, cpx.V1z)
    ])
    J2_sp = sparse.block_diag([
        p3.assemble_full_face_ghost_3d(s, 1.0, max_order=p - 1, l2_scale=True, cut_only=True)
        for s in (cpx.V2x, cpx.V2y, cpx.V2z)
    ])

    M1 = M1_sp.toarray()
    K = (cpx.D1.T @ (M2_sp + gamma_c * J2_sp) @ cpx.D1).toarray()
    M = M1 + beta_M * J1_sp.toarray()
    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)

    # Exact zero count vs expected (n0 - b0) + b1
    n_check = min(cpx.n1 - 1, cpx.n0 + 10)
    ev, vecs = linalg.eigh(K, M, subset_by_index=[0, n_check])
    n_zeros = int(np.sum(np.abs(ev) < 1e-8))
    expected_zeros = int(cpx.n0 - betti["b0"] + betti["b1"])
    pos_idx = np.where(ev > 1e-4)[0]
    pos_ev = ev[pos_idx]

    cond_m1_raw = float(np.linalg.cond(0.5 * (M1 + M1.T))) if cpx.n1 <= 650 else None
    cond_m1_stab = float(np.linalg.cond(M)) if cpx.n1 <= 650 else None

    leakage = None
    if compute_leakage:
        # Measure cross-baffle L2 energy leakage across y=0.5 for a right-hand source / excited mode:
        # Assemble lower-half (y < 0.5) mass matrices M1_bot and M1_top by cell weight indicator
        M1_bot = sparse.block_diag([
            p3.assemble_mass_matrix_3d(s, weight_fn=lambda pts: (pts[:, 1] < 0.5).astype(float))
            for s in (cpx.V1x, cpx.V1y, cpx.V1z)
        ]).toarray()
        M1_top = sparse.block_diag([
            p3.assemble_mass_matrix_3d(s, weight_fn=lambda pts: (pts[:, 1] > 0.5).astype(float))
            for s in (cpx.V1x, cpx.V1y, cpx.V1z)
        ]).toarray()
        # Solve shifted source problem (K + M) H = M1_bot @ e_test (source strictly in y < 0.5!)
        e_test = np.ones(cpx.n1)
        H_sol = linalg.solve(K + M, M1_bot @ e_test, assume_a="pos")
        e_bot = float(H_sol @ M1_bot @ H_sol)
        e_top = float(H_sol @ M1_top @ H_sol)
        leakage = float(e_top / max(e_bot + e_top, 1e-30))

    return {
        "p": p, "nx": nx, "ny": ny, "nz": nz, "diversified": diversified,
        "n0": int(cpx.n0), "n1": int(cpx.n1), "n2": int(cpx.n2), "n3": int(cpx.n3),
        "betti": [int(betti["b0"]), int(betti["b1"]), int(betti["b2"])],
        "zeros": n_zeros, "expected_zeros": expected_zeros,
        "exact_zero_match": n_zeros == expected_zeros,
        "lowest_pos": [float(x) for x in pos_ev[:6]],
        "cond_m1_raw": cond_m1_raw,
        "cond_m1_stab": cond_m1_stab,
        "cross_baffle_leakage": leakage,
    }


def solve_3d_multilevel_l1_dual_h(
    baffles,
    nx: int = 4,
    ny: int = 4,
    nz: int = 2,
    p: int = 1,
    gamma_c: float = 0.05,
    beta_M: float = 0.01,
) -> Dict[str, Any]:
    """Solve genuine L=1 multilevel 3D Dual H-field Maxwell eigenproblem with symmetric tip collar U1."""
    pos = p3.build_baffled_box_poset_3d((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), baffles, nx, ny, nz, max_level=1)
    gl0, gl1 = pos.levels[0], pos.levels[1]
    u0 = list(range(len(gl0.vertices)))
    # Symmetric tip-collar U1 around x_tip=0.5 (cx=2 at L=0), y_baf=0.523 (cy=2 at L=0), full z
    u1 = [v.vid for v in gl1.vertices if 2 <= v.cell_ijk[0] < 6 and 2 <= v.cell_ijk[1] < 6]
    cpx = p3.build_dthb_complex_3d(pos, p, [u0, u1], diversified=True)
    betti = cpx.verify_complex_and_betti()

    M1_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V1x, cpx.V1y, cpx.V1z)])
    M2_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V2x, cpx.V2y, cpx.V2z)])
    J1_sp = sparse.block_diag([
        p3.assemble_full_face_ghost_3d(s, 1.0, l2_scale=True, cut_only=True)
        for s in (cpx.V1x, cpx.V1y, cpx.V1z)
    ])
    J2_sp = sparse.block_diag([
        p3.assemble_full_face_ghost_3d(s, 1.0, max_order=p - 1, l2_scale=True, cut_only=True)
        for s in (cpx.V2x, cpx.V2y, cpx.V2z)
    ])

    K = (cpx.D1.T @ (M2_sp + gamma_c * J2_sp) @ cpx.D1).toarray()
    M = (M1_sp + beta_M * J1_sp).toarray()
    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)

    n_check = min(cpx.n1 - 1, cpx.n0 + 8)
    ev = linalg.eigvalsh(K, M, subset_by_index=[0, n_check])
    n_zeros = int(np.sum(np.abs(ev) < 1e-8))
    expected_zeros = int(cpx.n0 - betti["b0"] + betti["b1"])
    pos_ev = ev[ev > 1e-4]

    return {
        "level": 1,
        "p": p,
        "coarse_mesh": [nx, ny, nz],
        "n0": int(cpx.n0),
        "n1": int(cpx.n1),
        "n2": int(cpx.n2),
        "n3": int(cpx.n3),
        "betti": [int(betti["b0"]), int(betti["b1"]), int(betti["b2"])],
        "complex_residual_10": float(betti["complex_residual_10"]),
        "complex_residual_21": float(betti["complex_residual_21"]),
        "zeros": n_zeros,
        "expected_zeros": expected_zeros,
        "exact_zero_match": n_zeros == expected_zeros,
        "lowest_pos": [float(x) for x in pos_ev[:6]],
    }


def main() -> None:
    t0 = time.time()
    # (a) Full separating baffle y = 0.5 (delta_gap = 0): diversified vs unsplit leakage
    full_baffle = [(1, 0.5, 0.0, 1.0, 0.0, 1.0)]
    full_rows = []
    for p in (1, 2):
        full_rows.append(solve_3d_dual_h(full_baffle, 4, 4, 2, p, diversified=True, compute_leakage=True))
        full_rows.append(solve_3d_dual_h(full_baffle, 4, 4, 2, p, diversified=False, compute_leakage=True))

    # (b) Partial shifted PEC baffle [0, 0.5] x {0.523} x [0, 1]: p=1,2 refinement + sliver stabilization test
    partial_baffle = [(1, 0.523, 0.0, 0.5, 0.0, 1.0)]
    partial_rows = []
    for p, meshes in [(1, [(4, 4, 2), (6, 6, 4)]), (2, [(4, 4, 2), (4, 4, 4), (6, 6, 3)])]:
        for nx, ny, nz in meshes:
            partial_rows.append(solve_3d_dual_h(partial_baffle, nx, ny, nz, p, diversified=True))

    # (c) Thin sliver test: y = 0.5005 on 4x4x2 (delta/h = 0.002), p=2: unstabilized vs ghost-stabilized
    sliver_baffle = [(1, 0.5005, 0.0, 0.5, 0.0, 1.0)]
    sliver_unstab = solve_3d_dual_h(sliver_baffle, 4, 4, 2, 2, diversified=True, gamma_c=0.0, beta_M=0.0)
    sliver_stab = solve_3d_dual_h(sliver_baffle, 4, 4, 2, 2, diversified=True, gamma_c=0.05, beta_M=0.01)

    # (d) Exact 2D TE_z / Dual-H_z reference for (0,1)^2 \ ([0,0.5] x {0.523}) at n=32, p=2,
    # yielding the analytical 3D separable fundamental limit omega_1^2(2D) + pi^2 for (0,1)^3 \ ([0,0.5] x {0.523} x [0,1]).
    d2_ref = g4.assemble_baffled_cavity(32, 2, x_tip=0.5, y_baf=0.523, gamma_T=15.0, gamma_c=0.05, beta_M=0.01)
    ev2_ref = linalg.eigvalsh(d2_ref["G0_vol"], d2_ref["M0_vol"], subset_by_index=[0, 5])
    pos2_ref = ev2_ref[ev2_ref > 1e-4]
    w1_2d_ref = float(pos2_ref[0])
    w1_3d_ref = float(w1_2d_ref + math.pi ** 2)

    # (e) Genuine L=1 multilevel 3D Dual H-field eigenproblem on partial baffle
    ml_l1_p1 = solve_3d_multilevel_l1_dual_h(partial_baffle, 4, 4, 2, p=1)

    payload = {
        "full_separating_baffle": full_rows,
        "partial_baffle": partial_rows,
        "multilevel_l1_partial_baffle": ml_l1_p1,
        "partial_baffle_2d_ref": {
            "n_2d": 32,
            "p": 2,
            "x_tip": 0.5,
            "y_baf": 0.523,
            "w1_2d": w1_2d_ref,
            "w1_3d_limit": w1_3d_ref,
            "two_pi_sq": float(2.0 * math.pi ** 2),
        },
        "sliver_delta_0002h": {"unstabilized": sliver_unstab, "stabilized": sliver_stab},
        "runtime_s": round(time.time() - t0, 2),
    }
    out_path = PAPER_DIR / "generated" / "bench5_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    script_path = Path(__file__).resolve()
    full_p2_div = [r for r in full_rows if r["p"] == 2 and r["diversified"]][0]
    full_p2_uns = [r for r in full_rows if r["p"] == 2 and not r["diversified"]][0]
    part_p2_663 = [r for r in partial_rows if r["p"] == 2 and r["nx"] == 6][0]
    part_p1_664 = [r for r in partial_rows if r["p"] == 1 and r["nx"] == 6][0]

    rk5 = log_paper10_run(
        case_id="bench5_3d_dual_h_baffled",
        params={"y_full": 0.5, "y_partial": 0.523, "y_sliver": 0.5005, "gamma_c": 0.05, "beta_M": 0.01},
        metrics={
            "full_p2_div_leak": full_p2_div["cross_baffle_leakage"],
            "full_p2_unsplit_leak": full_p2_uns["cross_baffle_leakage"],
            "full_p2_div_w1": full_p2_div["lowest_pos"][0],
            "part_p1_664_zeros": part_p1_664["zeros"],
            "part_p1_664_expected": part_p1_664["expected_zeros"],
            "part_p1_664_w1": part_p1_664["lowest_pos"][0],
            "part_p2_663_zeros": part_p2_663["zeros"],
            "part_p2_663_expected": part_p2_663["expected_zeros"],
            "part_p2_663_w1": part_p2_663["lowest_pos"][0],
            "part_p2_663_w2": part_p2_663["lowest_pos"][1],
            "part_2d_32_w1": w1_2d_ref,
            "part_3d_ref_w1": w1_3d_ref,
            "sliver_cond_raw": sliver_unstab["cond_m1_raw"],
            "sliver_cond_stab": sliver_stab["cond_m1_stab"],
            "sliver_stab_w1": sliver_stab["lowest_pos"][0],
            "ml_l1_p1_zeros": ml_l1_p1["zeros"],
            "ml_l1_p1_expected": ml_l1_p1["expected_zeros"],
            "ml_l1_p1_w1": ml_l1_p1["lowest_pos"][0],
        },
        script_path=script_path,
    )
    print(f"Bench5 saved to {out_path} in {payload['runtime_s']}s")
    print(f"  Logged run: {rk5[:10]}")
    print("  Full baffle leakage: div=", full_p2_div["cross_baffle_leakage"], "unsplit=", full_p2_uns["cross_baffle_leakage"])
    print("  Sliver cond raw=", sliver_unstab["cond_m1_raw"], "stab=", sliver_stab["cond_m1_stab"])


if __name__ == "__main__":
    main()
