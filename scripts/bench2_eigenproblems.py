"""Paper 10 Benchmark 2: 4-Geometry Maxwell Eigenproblems (H1-ConsNK-Sing vs Dual-H, Polluted Single-Field, Unsplit-Stub, and alpha=0 Ablations)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import linalg
from scipy.special import jn_zeros, jnp_zeros

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
KERNELS_DIR = SCRIPTS_DIR / "kernels"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ledger_helper import log_paper10_run
from kernels.dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from kernels.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from kernels.p2_complex import _trimmed_deriv_matrix_1d, assemble_mass_matrix_2d, build_dthb_complex_2d
import kernels.verify_h1_consnk_4geometries as g4


def compute_stub_tip_perturbation(n_el: int, p: int, x_tip: float = 0.55, y_baf: float = 0.523, gamma_T: float = 15.0):
    """Assemble the spurious Nitsche penalty P_stub and B_bnd_stub on the unsplit tip cell (cx_tip, cy_b)."""
    h = 1.0 / n_el
    kx_p = open_uniform_knots(0.0, 1.0, n_el, p)
    ky_p = open_uniform_knots(0.0, 1.0, n_el, p)
    kx_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
    nbx_p, nby_p = n_el + p, n_el + p
    nbx_m, nby_m = n_el + p - 1, n_el + p - 1

    cy_b = int(np.floor(y_baf / h))
    cx_tip = int(np.floor(x_tip / h))

    # Reconstruct exact vertex and DOF ordering matching g4.assemble_baffled_cavity
    verts = []
    cell_to_verts = {}
    for cy in range(n_el):
        for cx in range(n_el):
            if cy == cy_b and cx < cx_tip:
                vb, vt = (cx, cy, -1), (cx, cy, +1)
                verts.extend([vb, vt])
                cell_to_verts[(cx, cy)] = [vb, vt]
            else:
                v = (cx, cy, 0)
                verts.append(v)
                cell_to_verts[(cx, cy)] = [v]

    adj = {v: set() for v in verts}
    for cy in range(n_el):
        for cx in range(n_el - 1):
            vl, vr = cell_to_verts[(cx, cy)], cell_to_verts[(cx + 1, cy)]
            if len(vl) == 1 and len(vr) == 1:
                adj[vl[0]].add(vr[0]); adj[vr[0]].add(vl[0])
            elif len(vl) == 2 and len(vr) == 2:
                adj[vl[0]].add(vr[0]); adj[vr[0]].add(vl[0])
                adj[vl[1]].add(vr[1]); adj[vr[1]].add(vl[1])
            elif len(vl) == 2 and len(vr) == 1:
                adj[vl[0]].add(vr[0]); adj[vr[0]].add(vl[0])
                adj[vl[1]].add(vr[0]); adj[vr[0]].add(vl[1])
    for cy in range(n_el - 1):
        for cx in range(n_el):
            vb, vt = cell_to_verts[(cx, cy)], cell_to_verts[(cx, cy + 1)]
            if len(vb) == 1 and len(vt) == 1:
                adj[vb[0]].add(vt[0]); adj[vt[0]].add(vb[0])
            elif len(vb) == 2 and len(vt) == 1:
                adj[vb[1]].add(vt[0]); adj[vt[0]].add(vb[1])
            elif len(vb) == 1 and len(vt) == 2:
                adj[vb[0]].add(vt[0]); adj[vt[0]].add(vb[0])

    def diversify(nbx, nby, px, py):
        dofs = []
        cmap = {v: [] for v in verts}
        for iy in range(nby):
            cy_lo, cy_hi = bspline_1d_support_cells(iy, n_el, py)
            for ix in range(nbx):
                cx_lo, cx_hi = bspline_1d_support_cells(ix, n_el, px)
                supp_v = set()
                for cy in range(cy_lo, cy_hi):
                    for cx in range(cx_lo, cx_hi):
                        supp_v.update(cell_to_verts[(cx, cy)])
                visited = set()
                for v0 in sorted(supp_v):
                    if v0 in visited:
                        continue
                    comp, stack = set(), [v0]
                    while stack:
                        u = stack.pop()
                        if u in comp:
                            continue
                        comp.add(u)
                        for w in adj[u]:
                            if w in supp_v and w not in comp:
                                stack.append(w)
                    visited.update(comp)
                    gid = len(dofs)
                    dofs.append((ix, iy, frozenset(comp)))
                    for u in comp:
                        cmap[u].append((gid, ix, iy))
        return dofs, cmap

    dofs_0, cmap_0 = diversify(nbx_p, nby_p, p, p)
    dofs_1x, cmap_1x = diversify(nbx_m, nby_p, p - 1, p)
    dofs_1y, cmap_1y = diversify(nbx_p, nby_m, p, p - 1)
    n0 = len(dofs_0)
    n1 = len(dofs_1x) + len(dofs_1y)

    P_stub = np.zeros((n1, n1))
    M0g_stub = np.zeros((n0, n0))
    B_bnd_stub = np.zeros((n0, n1))
    stub_len = x_tip - cx_tip * h
    if stub_len > 1e-13:
        v_tip = cell_to_verts[(cx_tip, cy_b)][0]
        gp, gw = _gauss_1d(p + 4)
        xs = cx_tip * h + gp * stub_len
        ds = gw * stub_len
        bx_m = bspline_eval_1d(kx_m, p - 1, xs, max_deriv=0, span_idx=cx_tip)[0]
        by_p = bspline_eval_1d(ky_p, p, np.array([y_baf]), max_deriv=0, span_idx=cy_b)[0]
        bx_p = bspline_eval_1d(kx_p, p, xs, max_deriv=0, span_idx=cx_tip)[0]
        idx1x = [g for g, _, _ in cmap_1x[v_tip]]
        Ex = np.zeros((len(xs), len(idx1x)))
        for loc, (_, ix, iy) in enumerate(cmap_1x[v_tip]):
            Ex[:, loc] = bx_m[:, ix] * by_p[0, iy]
        tau_pen = gamma_T * (p + 1) ** 2 / h
        # Two-sided stub penalty on the continuous unsplit tip cell
        P_stub[np.ix_(idx1x, idx1x)] += 2.0 * tau_pen * ((Ex.T * ds) @ Ex)

        idx0 = [g for g, _, _ in cmap_0[v_tip]]
        Q = np.zeros((len(xs), len(idx0)))
        for loc, (_, ix, iy) in enumerate(cmap_0[v_tip]):
            Q[:, loc] = bx_p[:, ix] * by_p[0, iy]
        M0g_stub[np.ix_(idx0, idx0)] += 2.0 * ((Q.T * ds) @ Q)
    return P_stub, M0g_stub, B_bnd_stub, stub_len / h


def run_disk_suite(gp: Dict[str, float]) -> Dict[str, Any]:
    R_disk = 0.41
    exact_te = sorted(
        [(jnp_zeros(1, 2)[0] / R_disk) ** 2] * 2
        + [(jnp_zeros(2, 2)[0] / R_disk) ** 2] * 2
        + [(jnp_zeros(0, 2)[0] / R_disk) ** 2] * 1
    )
    exact_tm = sorted([(jn_zeros(0, 2)[0] / R_disk) ** 2] + [(jn_zeros(1, 2)[0] / R_disk) ** 2] * 2)

    rows = []
    polluted_rows = []
    for p, ns in [(1, [12, 16, 24, 32, 48]), (2, [12, 16, 24, 32, 48]), (3, [10, 12, 16, 20, 24])]:
        pe1 = pe5 = peH = pn = None
        for n in ns:
            d = g4.assemble_circular_domain(n, p, R_disk, 0.0, gp["gamma_T"], gp["gamma_c"], gp["beta_M"])
            h = d["h"]
            C0 = gp["gamma_0"] * (h ** 0.5) * d["G0_m"] + (gp["gamma_p"] / h) * d["M0g"]
            ev, A_eff = g4.solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=10)
            n_neg = int(np.sum(ev < -1e-6))
            pos = ev[ev > 1e-4]
            n_spur = int(np.sum(pos < 18.0))
            e1 = abs(float(pos[0]) - exact_te[0]) / exact_te[0]
            e3 = abs(float(pos[2]) - exact_te[2]) / exact_te[2]
            e5 = abs(float(pos[4]) - exact_te[4]) / exact_te[4]

            evH_all = linalg.eigvalsh(d["AH"], d["Mass"], subset_by_index=[0, min(d["n1"] - 1, d["n0"] + 6)])
            n_zero_H = int(np.sum(np.abs(evH_all) < 1e-6))
            posH = evH_all[evH_all > 1e-4]
            eH = abs(float(posH[0]) - exact_tm[0]) / exact_tm[0]

            grad_min = None
            cond_c0 = None
            if n <= 32 and p in (1, 2):
                ev_g = g4.solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                grad_min = float(ev_g[0])
                cond_c0 = float(np.linalg.cond(0.5 * (C0 + C0.T)))

            r1 = float(np.log(pe1 / e1) / np.log(n / pn)) if pe1 else 0.0
            r5 = float(np.log(pe5 / e5) / np.log(n / pn)) if pe5 else 0.0
            rH = float(np.log(peH / eH) / np.log(n / pn)) if peH else 0.0
            rows.append({
                "p": p, "n": n, "n1": int(d["n1"]), "n0": int(d["n0"]), "h": float(h),
                "green_err": float(d["green_err"]), "n_neg": n_neg, "n_spur": n_spur,
                "w1": float(pos[0]), "err1": float(e1), "rate1": r1,
                "err3": float(e3), "err5": float(e5), "rate5": r5,
                "dual_zeros": n_zero_H, "dual_expected_zeros": int(d["n0"] - 1),
                "tm1": float(posH[0]), "tm1_err": float(eH), "tm1_rate": rH,
                "grad_min": grad_min, "cond_c0": cond_c0,
            })
            pe1, pe5, peH, pn = e1, e5, eH, n

            # Polluted single-field baseline for p=2, n<=32
            if p == 2 and n <= 32:
                ev_sf = linalg.eigvalsh(d["A"], d["Mass"], subset_by_index=[0, min(d["n1"] - 1, d["n0"] + 15)])
                pos_sf = ev_sf[ev_sf > 1e-4]
                spur_sf = pos_sf[pos_sf < 18.0]
                polluted_rows.append({
                    "p": 2, "n": n,
                    "n_spur_below_18": int(len(spur_sf)),
                    "first_3_spur": [float(x) for x in spur_sf[:3]],
                })

    return {"exact_te": exact_te[:5], "exact_tm1": float(exact_tm[0]), "rows": rows, "single_field_polluted": polluted_rows}


def run_baffled_cavity_suite(gp: Dict[str, float]) -> Dict[str, Any]:
    rows = []
    ablations = []
    for p in (1, 2):
        for n in (8, 12, 16, 24, 32):
            d = g4.assemble_baffled_cavity(n, p, gamma_T=gp["gamma_T"], gamma_c=gp["gamma_c"], beta_M=gp["beta_M"])
            h = d["h"]
            C0 = (
                gp["gamma_0"] * (h ** 0.5) * d["G0_m"]
                + (gp["gamma_p"] / h) * d["M0g"]
                + (gp["gamma_s"] / h) * d["M_sing"]
            )
            ev, A_eff = g4.solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
            n_neg = int(np.sum(ev < -1e-6))
            pos = ev[ev > 1e-4]
            n_spur = int(np.sum(pos < 2.0))
            evHz = linalg.eigvalsh(d["G0_vol"], d["M0_vol"], subset_by_index=[0, 6])
            posHz = evHz[evHz > 1e-4]
            grad_min = None
            if n <= 24:
                ev_g = g4.solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                grad_min = float(ev_g[0])
            rows.append({
                "p": p, "n": n, "h": float(h),
                "green_err": float(d["green_err"]), "n_neg": n_neg, "n_spur": n_spur,
                "eigs_primal": [float(x) for x in pos[:5]],
                "eigs_dual_hz": [float(x) for x in posHz[:3]],
                "grad_min": grad_min,
            })

            # Ablations at p=2, n in (16, 24)
            if p == 2 and n in (16, 24):
                # (1) Unsplit-stub Nitsche penalty (adds P_stub on unsplit tip cell)
                P_stub, M0g_stub, _, delta_over_h = compute_stub_tip_perturbation(n, p, gamma_T=gp["gamma_T"])
                A_stub = d["A"] + P_stub
                C0_stub = C0 + (gp["gamma_p"] / h) * M0g_stub
                ev_stub, _ = g4.solve_h1_consnk_lowest(A_stub, d["Mass"], d["B_ibp"], C0_stub, n_eigs=6)
                pos_stub = ev_stub[ev_stub > 1e-4]

                # (2) No-singular-collar ablation (gamma_s = 0 -> Costabel-Dauge locking on sliver tip)
                C0_nosing = gp["gamma_0"] * (h ** 0.5) * d["G0_m"] + (gp["gamma_p"] / h) * d["M0g"]
                ev_nosing, _ = g4.solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0_nosing, n_eigs=6)
                pos_nosing = ev_nosing[ev_nosing > 1e-4]

                # (3) Round 1 alpha=0 singular C0 check (gamma_0 = 0 -> rank-deficient C0 on interior)
                C0_a0 = (gp["gamma_p"] / h) * d["M0g"] + (gp["gamma_s"] / h) * d["M_sing"]
                evals_c0_a0 = linalg.eigvalsh(0.5 * (C0_a0 + C0_a0.T))
                c0_a0_zeros = int(np.sum(evals_c0_a0 < 1e-10))
                ablations.append({
                    "p": 2, "n": n, "delta_over_h": float(delta_over_h),
                    "split_w1": float(pos[0]),
                    "unsplit_stub_w1": float(pos_stub[0]),
                    "no_sing_collar_w1": float(pos_nosing[0]),
                    "alpha0_c0_zero_count": c0_a0_zeros,
                    "c0_sing_min_eig": float(np.min(linalg.eigvalsh(0.5 * (C0 + C0.T)))),
                })

    # Compute Dual Hz Richardson reference on tip-aligned meshes n=20, 40 (0.55*20=11, 0.55*40=22)
    ref_hz_vals = {}
    for n_ref in (20, 40):
        d_ref = g4.assemble_baffled_cavity(n_ref, 2, gamma_T=gp["gamma_T"], gamma_c=gp["gamma_c"], beta_M=gp["beta_M"])
        ev_ref = linalg.eigvalsh(d_ref["G0_vol"], d_ref["M0_vol"], subset_by_index=[0, 5])
        ref_hz_vals[n_ref] = ev_ref[ev_ref > 1e-4][:3]
    ref_rich = (2.0 * ref_hz_vals[40] - ref_hz_vals[20]).tolist()
    ref_rich[1] = float(np.pi ** 2)

    return {
        "ref_richardson": [float(x) for x in ref_rich],
        "ref_dual_hz_n20": [float(x) for x in ref_hz_vals[20]],
        "ref_dual_hz_n40": [float(x) for x in ref_hz_vals[40]],
        "rows": rows,
        "ablations": ablations,
    }


def run_lshape_suite(gp: Dict[str, float]) -> Dict[str, Any]:
    exact_L = [1.475621824, 3.534031367, 9.869604401, 9.869604401, 11.389479398]
    rows = []
    for box_name, box, ns in [
        ("shifted", (-1.13, 1.07, -1.11, 1.09), [12, 18, 24, 32, 40, 48]),
        ("odd_cell_center", (-1.0, 1.0, -1.0, 1.0), [11, 15, 19, 25, 31]),
    ]:
        for p in (1, 2):
            for n in ns:
                d = g4.assemble_lshape_fast(n, p, box=box, gamma_T=gp["gamma_T"], gamma_c=gp["gamma_c"], beta_M=gp["beta_M"])
                h = d["h"]
                C0 = (
                    gp["gamma_0"] * (h ** 0.5) * d["G0_m"]
                    + (gp["gamma_p"] / h) * d["M0g"]
                    + (gp["gamma_s"] / h) * d["M_sing"]
                )
                ev, A_eff = g4.solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
                n_neg = int(np.sum(ev < -1e-6))
                pos = ev[ev > 1e-4]
                n_spur = int(np.sum(pos < 1.0))
                e1 = abs(float(pos[0]) - exact_L[0]) / exact_L[0]
                e2 = abs(float(pos[1]) - exact_L[1]) / exact_L[1]
                grad_min = None
                if n <= 20:
                    ev_g = g4.solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                    grad_min = float(ev_g[0])
                rows.append({
                    "grid": box_name, "p": p, "n": n, "h": float(h),
                    "green_err": float(d["green_err"]), "n_neg": n_neg, "n_spur": n_spur,
                    "eigs": [float(x) for x in pos[:4]],
                    "err1": float(e1), "err2": float(e2),
                    "grad_min": grad_min,
                })
    return {"exact_L": exact_L, "rows": rows}


def run_coax_suite(gp: Dict[str, float]) -> Dict[str, Any]:
    R_in, R_out = 0.18, 0.42
    exact_te, exact_tm = g4.exact_coax_modes(R_in, R_out)
    rows = []
    for p in (1, 2):
        p_tem = pe1 = pn = None
        for n in (12, 16, 24, 32):
            d = g4.assemble_circular_domain(n, p, R_out, R_in, gp["gamma_T"], gp["gamma_c"], gp["beta_M"])
            h = d["h"]
            C0 = gp["gamma_0"] * (h ** 0.5) * d["G0_m"] + (gp["gamma_p"] / h) * d["M0g"]
            ev, A_eff = g4.solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
            n_neg = int(np.sum(ev < -1e-6))
            w_tem = float(ev[0])
            w_te1 = float(ev[1])
            w_te3 = float(ev[3])
            e1 = abs(w_te1 - exact_te[0]) / exact_te[0]
            r_tem = float(np.log(p_tem / w_tem) / np.log(n / pn)) if p_tem else 0.0
            r1 = float(np.log(pe1 / e1) / np.log(n / pn)) if pe1 else 0.0

            evH_all = linalg.eigvalsh(d["AH"], d["Mass"], subset_by_index=[0, min(d["n1"] - 1, d["n0"] + 6)])
            n_zero_H = int(np.sum(np.abs(evH_all) < 1e-6))
            posH = evH_all[evH_all > 1e-4]
            eH = abs(float(posH[0]) - exact_tm[0]) / exact_tm[0]
            ev_g = g4.solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=3)

            rows.append({
                "p": p, "n": n, "h": float(h), "n0": int(d["n0"]),
                "green_err": float(d["green_err"]), "n_neg": n_neg,
                "w_tem": w_tem, "rate_tem": r_tem,
                "w_te1": w_te1, "err_te1": float(e1), "rate_te1": r1,
                "w_te3": w_te3,
                "grad_eigs": [float(x) for x in ev_g[:3]],
                "dual_zeros": n_zero_H, "dual_expected_zeros": int(d["n0"]),
                "tm1_err": float(eH),
            })
            p_tem, pe1, pn = w_tem, e1, n
    return {"exact_te": exact_te[:4], "exact_tm1": float(exact_tm[0]), "rows": rows}


def run_multilevel_l1_suite() -> Dict[str, Any]:
    """Solve genuine L=1 multilevel 2D Maxwell eigenproblems (Dual H and Dual Hz) on the baffled cavity."""
    dom = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), [(0.0, 1.0, 0.0, 1.0)], slits=[((0.0, 0.523), (0.55, 0.523))])
    rows = []

    def _solve_case(label: str, n_coarse: int, max_level: int, p: int) -> Dict[str, Any]:
        pos = build_graph_poset_2d(dom, n_coarse, n_coarse, max_level=max_level, quad_order=3)
        u_sets = [list(range(len(pos.levels[0].vertices)))]
        if max_level == 1:
            gl1 = pos.levels[1]
            # Symmetric tip-collar U1 around (0.55, 0.523) satisfying Assumption (A1)-(A3)
            u1 = [v.vid for v in gl1.vertices if 4 <= v.cell_ij[0] < 12 and 4 <= v.cell_ij[1] < 12]
            u_sets.append(u1)
        cpx = build_dthb_complex_2d(pos, p, u_sets, diversified=True)
        betti = cpx.verify_complex_and_betti()
        M0 = assemble_mass_matrix_2d(cpx.V0)
        M1 = linalg.block_diag(assemble_mass_matrix_2d(cpx.V1x), assemble_mass_matrix_2d(cpx.V1y))
        M2 = assemble_mass_matrix_2d(cpx.V2)
        K1 = 0.5 * ((cpx.D1.T @ M2 @ cpx.D1) + (cpx.D1.T @ M2 @ cpx.D1).T)
        M1s = 0.5 * (M1 + M1.T)
        ev1 = linalg.eigvalsh(K1, M1s, subset_by_index=[0, cpx.n0 + 5])
        n_zeros = int(np.sum(np.abs(ev1) < 1e-8))
        pos1 = ev1[ev1 > 1e-4]

        G0 = 0.5 * ((cpx.D0.T @ M1s @ cpx.D0) + (cpx.D0.T @ M1s @ cpx.D0).T)
        M0s = 0.5 * (M0 + M0.T)
        ev0 = linalg.eigvalsh(G0, M0s, subset_by_index=[0, 5])
        pos0 = ev0[ev0 > 1e-4]
        return {
            "label": label,
            "level": max_level,
            "p": p,
            "n_coarse": n_coarse,
            "n0": int(cpx.n0),
            "n1": int(cpx.n1),
            "n2": int(cpx.n2),
            "betti": [int(betti["b0"]), int(betti["b1"])],
            "complex_residual": float(betti["complex_residual"]),
            "dual_h_zeros": n_zeros,
            "dual_h_expected_zeros": int(cpx.n0 - betti["b0"] + betti["b1"]),
            "dual_h_eigs": [float(x) for x in pos1[:4]],
            "dual_hz_eigs": [float(x) for x in pos0[:3]],
        }

    rows.append(_solve_case("L0_uniform_8x8", 8, 0, 2))
    rows.append(_solve_case("L1_tip_collar_8x8", 8, 1, 2))
    rows.append(_solve_case("L0_uniform_16x16", 16, 0, 2))
    return {"rows": rows}


def main() -> None:
    t0 = time.time()
    gp = dict(g4.UNIVERSAL_PARAMS)
    disk = run_disk_suite(gp)
    baffle = run_baffled_cavity_suite(gp)
    lshape = run_lshape_suite(gp)
    coax = run_coax_suite(gp)
    ml_l1 = run_multilevel_l1_suite()

    payload = {
        "universal_params": gp,
        "disk": disk,
        "baffled_cavity": baffle,
        "lshape": lshape,
        "coaxial": coax,
        "multilevel_l1": ml_l1,
        "runtime_s": round(time.time() - t0, 2),
    }
    out_path = PAPER_DIR / "generated" / "bench2_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    script_path = Path(__file__).resolve()
    extra = [KERNELS_DIR / "verify_h1_consnk_4geometries.py"]

    d_p2_n48 = [r for r in disk["rows"] if r["p"] == 2 and r["n"] == 48][0]
    d_p3_n24 = [r for r in disk["rows"] if r["p"] == 3 and r["n"] == 24][0]
    d_p1_n48 = [r for r in disk["rows"] if r["p"] == 1 and r["n"] == 48][0]
    rk_disk = log_paper10_run(
        case_id="bench2_unfitted_disk",
        params={"R": 0.41, **gp},
        metrics={
            "p1_n48_err1": d_p1_n48["err1"], "p1_n48_rate1": d_p1_n48["rate1"],
            "p2_n48_err1": d_p2_n48["err1"], "p2_n48_rate1": d_p2_n48["rate1"],
            "p3_n24_err1": d_p3_n24["err1"], "p3_n24_rate1": d_p3_n24["rate1"],
            "p2_n48_dual_tm1_err": d_p2_n48["tm1_err"], "p2_n48_dual_tm1_rate": d_p2_n48["tm1_rate"],
            "p2_n32_grad_min": [r for r in disk["rows"] if r["p"] == 2 and r["n"] == 32][0]["grad_min"],
            "max_spur_primal": max(r["n_spur"] for r in disk["rows"]),
            "sf_n32_spur": [r for r in disk["single_field_polluted"] if r["n"] == 32][0]["n_spur_below_18"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )

    b_p2_n32 = [r for r in baffle["rows"] if r["p"] == 2 and r["n"] == 32][0]
    ab_n16 = [r for r in baffle["ablations"] if r["n"] == 16][0]
    ab_n24 = [r for r in baffle["ablations"] if r["n"] == 24][0]
    rk_baf = log_paper10_run(
        case_id="bench2_baffled_cavity",
        params={"x_tip": 0.55, "y_baf": 0.523, **gp},
        metrics={
            "p2_n32_w1": b_p2_n32["eigs_primal"][0],
            "p2_n32_w2": b_p2_n32["eigs_primal"][1],
            "p2_n32_dual_w1": b_p2_n32["eigs_dual_hz"][0],
            "n16_split_w1": ab_n16["split_w1"],
            "n16_no_sing_w1": ab_n16["no_sing_collar_w1"],
            "n24_split_w1": ab_n24["split_w1"],
            "n24_no_sing_w1": ab_n24["no_sing_collar_w1"],
            "n24_alpha0_c0_zeros": ab_n24["alpha0_c0_zero_count"],
            "max_spur": max(r["n_spur"] for r in baffle["rows"]),
        },
        script_path=script_path,
        extra_input_files=extra,
    )

    l_sh_p2_48 = [r for r in lshape["rows"] if r["grid"] == "shifted" and r["p"] == 2 and r["n"] == 48][0]
    l_odd_p2_31 = [r for r in lshape["rows"] if r["grid"] == "odd_cell_center" and r["p"] == 2 and r["n"] == 31][0]
    rk_lsh = log_paper10_run(
        case_id="bench2_lshape_resonator",
        params=gp,
        metrics={
            "shifted_p2_n48_w1": l_sh_p2_48["eigs"][0],
            "shifted_p2_n48_err1": l_sh_p2_48["err1"],
            "odd_p2_n31_w1": l_odd_p2_31["eigs"][0],
            "odd_p2_n31_err1": l_odd_p2_31["err1"],
            "max_spur": max(r["n_spur"] for r in lshape["rows"]),
        },
        script_path=script_path,
        extra_input_files=extra,
    )

    c_p2_32 = [r for r in coax["rows"] if r["p"] == 2 and r["n"] == 32][0]
    rk_coax = log_paper10_run(
        case_id="bench2_coaxial_annulus",
        params={"R_in": 0.18, "R_out": 0.42, **gp},
        metrics={
            "p2_n32_tem": c_p2_32["w_tem"],
            "p2_n32_tem_rate": c_p2_32["rate_tem"],
            "p2_n32_te1_err": c_p2_32["err_te1"],
            "p2_n32_te1_rate": c_p2_32["rate_te1"],
            "p2_n32_grad2": c_p2_32["grad_eigs"][1],
            "p2_n32_dual_zeros": c_p2_32["dual_zeros"],
            "p2_n32_dual_expected": c_p2_32["dual_expected_zeros"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )
    print(f"Bench2 saved to {out_path} in {payload['runtime_s']}s")
    print(f"  Logged runs: {rk_disk[:10]}, {rk_baf[:10]}, {rk_lsh[:10]}, {rk_coax[:10]}")
    print("  Baffle ablations:", baffle["ablations"])
    print("  Disk polluted baseline:", disk["single_field_polluted"])


if __name__ == "__main__":
    main()
