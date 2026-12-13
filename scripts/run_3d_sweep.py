#!/usr/bin/env python3
"""Local CPU 3D Primal-E Maxwell sweep across full/partial baffles and sliver offsets down to 1e-6."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, sparse

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from kernels.exact_graph import _gauss_1d
import kernels.p3_complex_3d as p3


BBOX = (0.0, 1.0, 0.0, 0.8, 0.0, 0.6)


def analytical_septum_eigs(xb: float, ly: float = 0.8, lz: float = 0.6, count: int = 12) -> List[float]:
    """Exact curl-curl eigenvalues on [0, xb] x [0, ly] x [0, lz] union [xb, 1] x [0, ly] x [0, lz]."""
    vals: List[float] = []
    for lx in (xb, 1.0 - xb):
        for m in range(6):
            for n in range(6):
                for k in range(6):
                    nz = int(m > 0) + int(n > 0) + int(k > 0)
                    if nz < 2:
                        continue
                    lam = (math.pi ** 2) * ((m / lx) ** 2 + (n / ly) ** 2 + (k / lz) ** 2)
                    mult = 2 if nz == 3 else 1
                    vals.extend([lam] * mult)
    vals.sort()
    return vals[:count]


def _assemble_split_septum_nitsche_3d(
    pos,
    cpx,
    xb: float,
    p: int,
    gamma_T: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble split-baffle Nitsche tangential PEC and IBP normal trace terms on x = xb."""
    gl = pos.levels[-1]
    hx = gl.hx
    gp, gw = _gauss_1d(p + 3)
    n0, n1 = cpx.n0, cpx.n1
    o1y = cpx.V1x.n_dof
    o1z = cpx.V1x.n_dof + cpx.V1y.n_dof

    N_nit = np.zeros((n1, n1))
    P_nit = np.zeros((n1, n1))
    B_sep = np.zeros((n0, n1))
    M0_sep = np.zeros((n0, n0))
    tau = gamma_T * ((p + 1) ** 2) / hx

    for v in gl.vertices:
        sx0, sx1, sy0, sy1, sz0, sz1 = v.sub_box
        if abs(sx1 - xb) < 1e-12:
            nx_sgn = 1.0
        elif abs(sx0 - xb) < 1e-12:
            nx_sgn = -1.0
        else:
            continue
        GY, GZ = np.meshgrid(sy0 + gp * (sy1 - sy0), sz0 + gp * (sz1 - sz0), indexing="ij")
        WY, WZ = np.meshgrid(gw * (sy1 - sy0), gw * (sz1 - sz0), indexing="ij")
        pts = np.column_stack([np.full(GY.size, xb), GY.ravel(), GZ.ravel()])
        ds = (WY * WZ).ravel()

        a0, o0 = cpx.V0.eval_on_vertex(v.vid, pts, max_deriv=0, span_override=True)
        a1x, o1x_e = cpx.V1x.eval_on_vertex(v.vid, pts, max_deriv=1, span_override=True)
        a1y, o1y_e = cpx.V1y.eval_on_vertex(v.vid, pts, max_deriv=1, span_override=True)
        a1z, o1z_e = cpx.V1z.eval_on_vertex(v.vid, pts, max_deriv=1, span_override=True)

        l1 = list(a1x) + [o1y + int(i) for i in a1y] + [o1z + int(i) for i in a1z]
        m_loc = len(l1)
        Ey_loc = np.zeros((len(pts), m_loc))
        Ez_loc = np.zeros((len(pts), m_loc))
        En_loc = np.zeros((len(pts), m_loc))
        Cy_loc = np.zeros((len(pts), m_loc))
        Cz_loc = np.zeros((len(pts), m_loc))

        nx_c, ny_c, nz_c = len(a1x), len(a1y), len(a1z)
        if nx_c:
            En_loc[:, :nx_c] = nx_sgn * o1x_e[0]
            Cy_loc[:, :nx_c] = nx_sgn * o1x_e[2]
            Cz_loc[:, :nx_c] = nx_sgn * o1x_e[3]
        if ny_c:
            Ey_loc[:, nx_c : nx_c + ny_c] = o1y_e[0]
            Cy_loc[:, nx_c : nx_c + ny_c] = -nx_sgn * o1y_e[1]
        if nz_c:
            Ez_loc[:, nx_c + ny_c :] = o1z_e[0]
            Cz_loc[:, nx_c + ny_c :] = -nx_sgn * o1z_e[1]

        N_nit[np.ix_(l1, l1)] += (Cy_loc.T * ds) @ Ey_loc + (Cz_loc.T * ds) @ Ez_loc
        P_nit[np.ix_(l1, l1)] += tau * ((Ey_loc.T * ds) @ Ey_loc + (Ez_loc.T * ds) @ Ez_loc)
        if len(a0):
            Q = o0[0]
            B_sep[np.ix_(a0, l1)] += (Q.T * ds) @ En_loc
            M0_sep[np.ix_(a0, a0)] += (Q.T * ds) @ Q
    return N_nit, P_nit, B_sep, M0_sep


def _outer_pec_interior_masks(cpx) -> Tuple[np.ndarray, np.ndarray]:
    """Return interior DOF indices after homogeneous PEC elimination on outer box walls."""
    def _keep(sp, axes_zero: Tuple[int, ...]) -> np.ndarray:
        dl = sp.levels[-1]
        E = sp.extraction
        keep = np.ones(sp.n_dof, dtype=bool)
        for a in range(sp.n_dof):
            for c in E[a, :].nonzero()[1]:
                it = dl.dof_tensor[c]
                ix = it % dl.nbx
                rem = it // dl.nbx
                iy = rem % dl.nby
                iz = rem // dl.nby
                if 0 in axes_zero and (ix == 0 or ix == dl.nbx - 1):
                    keep[a] = False
                    break
                if 1 in axes_zero and (iy == 0 or iy == dl.nby - 1):
                    keep[a] = False
                    break
                if 2 in axes_zero and (iz == 0 or iz == dl.nbz - 1):
                    keep[a] = False
                    break
        return np.flatnonzero(keep)

    i0 = _keep(cpx.V0, (0, 1, 2))
    i1x = _keep(cpx.V1x, (1, 2))
    i1y = _keep(cpx.V1y, (0, 2)) + cpx.V1x.n_dof
    i1z = _keep(cpx.V1z, (0, 1)) + cpx.V1x.n_dof + cpx.V1y.n_dof
    return i0, np.concatenate([i1x, i1y, i1z])


def solve_primal_3d_case(
    mesh: Tuple[int, int, int],
    p: int,
    config: str,
    baffles: List[Tuple[int, float, float, float, float, float]],
    x_baffle: float,
    diversified: bool,
    gamma_g: float,
    gamma_c: Optional[float] = None,
    gamma_T: float = 15.0,
    compute_leakage: bool = False,
    compute_raw_cond: bool = True,
) -> Dict[str, Any]:
    """Assemble and solve 3D Primal-E mixed Nitsche-Kikuchi eigenproblem on [0,1]x[0,0.8]x[0,0.6]."""
    t_asm0 = time.perf_counter()
    nx, ny, nz = mesh
    pos = p3.build_baffled_box_poset_3d(BBOX, baffles, nx, ny, nz, 0)
    cpx = p3.build_dthb_complex_3d(pos, p, [list(range(len(pos.levels[0].vertices)))], diversified=diversified)

    d1d0 = (cpx.D1 @ cpx.D0).toarray()
    d2d1 = (cpx.D2 @ cpx.D1).toarray()
    d1d0_inf = float(np.max(np.abs(d1d0))) if d1d0.size else 0.0
    d2d1_inf = float(np.max(np.abs(d2d1))) if d2d1.size else 0.0

    M1_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V1x, cpx.V1y, cpx.V1z)])
    M2_sp = sparse.block_diag([p3.assemble_mass_matrix_3d(s) for s in (cpx.V2x, cpx.V2y, cpx.V2z)])

    gc = (5.0 * gamma_g) if gamma_c is None else gamma_c
    bm = gamma_g

    if bm > 0.0 or gc > 0.0:
        J1_sp = sparse.block_diag([
            p3.assemble_full_face_ghost_3d(s, 1.0, l2_scale=True, cut_only=True)
            for s in (cpx.V1x, cpx.V1y, cpx.V1z)
        ])
        J2_sp = sparse.block_diag([
            p3.assemble_full_face_ghost_3d(s, 1.0, max_order=p - 1, l2_scale=True, cut_only=True)
            for s in (cpx.V2x, cpx.V2y, cpx.V2z)
        ])
    else:
        J1_sp = sparse.csr_matrix((cpx.n1, cpx.n1))
        J2_sp = sparse.csr_matrix((cpx.n2, cpx.n2))

    M1 = M1_sp.toarray()
    Mass = (M1_sp + bm * J1_sp).toarray()
    K_rot = (cpx.D1.T @ (M2_sp + gc * J2_sp) @ cpx.D1).toarray()
    N_nit, P_nit, B_sep, M0_sep = _assemble_split_septum_nitsche_3d(pos, cpx, x_baffle, p, gamma_T=gamma_T)

    D0 = cpx.D0.toarray()
    A_full = K_rot + N_nit + N_nit.T + P_nit
    B_full = D0.T @ Mass - B_sep
    h_avg = 1.0 / nx
    C0_full = 0.01 * (h_avg ** 0.5) * (D0.T @ Mass @ D0) + (50.0 / h_avg) * M0_sep

    i0, i1 = _outer_pec_interior_masks(cpx)
    A_i = A_full[np.ix_(i1, i1)]
    M1_i = M1[np.ix_(i1, i1)]
    M_i = Mass[np.ix_(i1, i1)]
    B_i = B_full[np.ix_(i0, i1)]
    C0_i = 0.5 * (C0_full[np.ix_(i0, i0)] + C0_full[np.ix_(i0, i0)].T)
    A_eff = A_i + B_i.T @ linalg.solve(C0_i, B_i, assume_a="pos")
    A_eff = 0.5 * (A_eff + A_eff.T)
    M_i = 0.5 * (M_i + M_i.T)
    M1_i = 0.5 * (M1_i + M1_i.T)
    asm_s = time.perf_counter() - t_asm0

    t_sol0 = time.perf_counter()
    sv_raw = linalg.svdvals(M1_i) if compute_raw_cond else None
    cond_m1 = float(sv_raw[0] / max(sv_raw[-1], 1e-300)) if sv_raw is not None else None
    sv_stab = linalg.svdvals(M_i)
    cond_m1_stab = float(sv_stab[0] / max(sv_stab[-1], 1e-300))

    n_eigs = min(16, len(i1) - 1)
    ev = linalg.eigvalsh(A_eff, M_i, subset_by_index=[0, n_eigs - 1])
    n_neg = int(np.sum(ev < -1e-6))
    pos_ev = [float(x) for x in ev[ev > 1e-4][:12]]

    leakage = None
    if compute_leakage:
        M_left_full = sparse.block_diag([
            p3.assemble_mass_matrix_3d(s, weight_fn=lambda pts: (pts[:, 0] < x_baffle).astype(float))
            for s in (cpx.V1x, cpx.V1y, cpx.V1z)
        ]).toarray()
        M_right_full = sparse.block_diag([
            p3.assemble_mass_matrix_3d(s, weight_fn=lambda pts: (pts[:, 0] > x_baffle).astype(float))
            for s in (cpx.V1x, cpx.V1y, cpx.V1z)
        ]).toarray()
        M_left = M_left_full[np.ix_(i1, i1)]
        M_right = M_right_full[np.ix_(i1, i1)]
        e_test = np.ones(len(i1))
        E_sol = linalg.solve(A_eff + M_i, M_left @ e_test, assume_a="pos")
        e_l = float(E_sol @ M_left @ E_sol)
        e_r = float(E_sol @ M_right @ E_sol)
        leakage = float(e_r / max(e_l + e_r, 1e-30))
    solve_s = time.perf_counter() - t_sol0

    ref_eigs = analytical_septum_eigs(x_baffle) if config in ("A_full_septum", "sliver_full_septum") else None
    rel_errs = (
        [abs(a - b) / b for a, b in zip(pos_ev, ref_eigs)]
        if ref_eigs is not None and len(pos_ev) >= len(ref_eigs)
        else ([abs(pos_ev[0] - ref_eigs[0]) / ref_eigs[0]] if (ref_eigs is not None and pos_ev) else None)
    )

    return {
        "skipped": False,
        "mesh": list(mesh),
        "p": p,
        "config": config,
        "diversified": diversified,
        "x_baffle": float(x_baffle),
        "gamma_g": float(gamma_g),
        "gamma_c": float(gc),
        "beta_M": float(bm),
        "n0": int(cpx.n0),
        "n1": int(cpx.n1),
        "n2": int(cpx.n2),
        "n3": int(cpx.n3),
        "dim_v0_int": int(len(i0)),
        "dim_v1_int": int(len(i1)),
        "d1d0_inf": d1d0_inf,
        "d2d1_inf": d2d1_inf,
        "lift_residual_0": float(cpx.lift_residual_0),
        "lift_residual_1": float(cpx.lift_residual_1),
        "lift_residual_2": float(cpx.lift_residual_2),
        "cond_m1": cond_m1,
        "cond_m1_stab": cond_m1_stab,
        "n_neg_eigs": n_neg,
        "first_12_nonzero_eigs": pos_ev,
        "analytical_12_eigs": ref_eigs,
        "rel_eig_errors": rel_errs,
        "cross_baffle_leakage_ratio": leakage,
        "asm_s": round(asm_s, 4),
        "solve_s": round(solve_s, 4),
    }


def main() -> None:
    t0 = time.time()
    spectral_results: List[Dict[str, Any]] = []

    meshes = [(4, 3, 3), (5, 4, 3), (6, 4, 3)]
    for config, baffles in [
        ("A_full_septum", [(0, 0.42, 0.0, 0.8, 0.0, 0.6)]),
        ("B_partial_iris", [(0, 0.42, 0.0, 0.4, 0.0, 0.6)]),
    ]:
        for mesh in meshes:
            for p in (1, 2):
                for div in (True, False):
                    r = solve_primal_3d_case(
                        mesh=mesh,
                        p=p,
                        config=config,
                        baffles=baffles,
                        x_baffle=0.42,
                        diversified=div,
                        gamma_g=0.01,
                        gamma_c=0.05,
                        compute_leakage=(config == "A_full_septum"),
                    )
                    spectral_results.append(r)

    sliver_results: List[Dict[str, Any]] = []
    delta_h_list = [0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    gamma_list = [0.0, 0.001, 0.01, 0.1]

    for p, mesh, x_base in [(2, (4, 3, 3), 0.5), (1, (5, 4, 3), 0.4)]:
        hx = 1.0 / mesh[0]
        for dh in delta_h_list:
            xb = x_base + dh * hx
            baffles = [(0, xb, 0.0, 0.8, 0.0, 0.6)]
            for gg in gamma_list:
                r = solve_primal_3d_case(
                    mesh=mesh,
                    p=p,
                    config="sliver_full_septum",
                    baffles=baffles,
                    x_baffle=xb,
                    diversified=True,
                    gamma_g=gg,
                    gamma_c=5.0 * gg,
                    compute_leakage=False,
                    compute_raw_cond=(gg == 0.0),
                )
                r["delta_h"] = dh
                sliver_results.append(r)

    wall_s = round(time.time() - t0, 2)
    payload = {
        "sweep": "p10_maxwell_3d_cpu_sweep",
        "backend": "CPU-SciPy-LAPACK",
        "wall_s": wall_s,
        "spectral_results": spectral_results,
        "sliver_results": sliver_results,
    }
    out_path = PAPER_DIR / "results" / "p10_maxwell_3d_sweep.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(spectral_results)} spectral + {len(sliver_results)} sliver runs to {out_path} in {wall_s}s")


if __name__ == "__main__":
    main()
