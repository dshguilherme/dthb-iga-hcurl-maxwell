"""Paper 10 Benchmark 3: 3D 2:1 Hanging-Face Trace Transfer, mu-Jump Consistency, Indefinite Mixed Source, and Mod-R2-3 Mixed PEC+Impedance Coaxial Scattering."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parent.parent.parent
PAPER_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
KERNELS_DIR = SCRIPTS_DIR / "kernels"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ledger_helper import log_paper10_run
from kernels.dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from kernels.exact_graph import _gauss_1d
from kernels.p2_complex import _trimmed_deriv_matrix_1d
import kernels.verify_h1_consnk_4geometries as g4
import kernels.verify_thm2_hanging_and_source as t2


def run_hanging_face_3d_study() -> List[Dict[str, Any]]:
    """Compute exact 3D 2:1 hanging-face trace transfer constants C_tr^2."""
    rows = []
    for p in (1, 2, 3):
        meta, Z = t2.build_3d_curl_basis_on_box(p)
        nd = Z.shape[1]
        gp, gw = _gauss_1d(p + 2)

        def box_mass(xb, yb, zb):
            px = xb[0] + gp * (xb[1] - xb[0])
            py = yb[0] + gp * (yb[1] - yb[0])
            pz = zb[0] + gp * (zb[1] - zb[0])
            GX, GY, GZ = np.meshgrid(px, py, pz, indexing="ij")
            WX, WY, WZ = np.meshgrid(gw * (xb[1] - xb[0]), gw * (yb[1] - yb[0]), gw * (zb[1] - zb[0]), indexing="ij")
            pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])
            w = (WX * WY * WZ).ravel()
            Q1, Q2, Q3 = t2.eval_3d_curl_polys(meta, Z, pts, x_shift=1.0, dx_order=0)
            return (Q1.T * w) @ Q1 + (Q2.T * w) @ Q2 + (Q3.T * w) @ Q3

        M_c_full = box_mass((1.0, 2.0), (0.0, 1.0), (0.0, 1.0))
        quads = [((0.0, 0.5), (0.0, 0.5)), ((0.5, 1.0), (0.0, 0.5)), ((0.0, 0.5), (0.5, 1.0)), ((0.5, 1.0), (0.5, 1.0))]
        M_f_list = [box_mass((0.5, 1.0), yb, zb) for yb, zb in quads]

        def face_quad_gram(yb, zb, k_order):
            py = yb[0] + gp * (yb[1] - yb[0])
            pz = zb[0] + gp * (zb[1] - zb[0])
            GY, GZ = np.meshgrid(py, pz, indexing="ij")
            WY, WZ = np.meshgrid(gw * (yb[1] - yb[0]), gw * (zb[1] - zb[0]), indexing="ij")
            pts = np.column_stack([np.ones(GY.size), GY.ravel(), GZ.ravel()])
            w = (WY * WZ).ravel()
            Q1, Q2, Q3 = t2.eval_3d_curl_polys(meta, Z, pts, x_shift=1.0, dx_order=k_order)
            return (Q1.T * w) @ Q1 + (Q2.T * w) @ Q2 + (Q3.T * w) @ Q3

        F_grams = [[face_quad_gram(yb, zb, k) for k in range(p + 1)] for yb, zb in quads]

        for mode, n_q in [("single_quad", 1), ("union_4_quads", 4)]:
            for k_max in (p - 1, p):
                for h_label, h_e in [("h_c", 1.0), ("h_f", 0.5)]:
                    if h_label == "h_f" and k_max == p:
                        continue
                    S_tot = np.zeros((nd, nd))
                    for qi in range(n_q):
                        J_q = sum((h_e ** (2 * k + 1)) * F_grams[qi][k] for k in range(k_max + 1))
                        X = linalg.solve(M_f_list[qi] + J_q, J_q, assume_a="pos")
                        S_tot += J_q - J_q @ X
                    S_tot = 0.5 * (S_tot + S_tot.T)
                    c_tr_sq = {}
                    for eps in (1.0, 1e-4, 1e-8):
                        M_sliv = box_mass((1.0, 1.0 + eps), (0.0, 1.0), (0.0, 1.0))
                        B_mat = 0.5 * ((M_sliv + S_tot) + (M_sliv + S_tot).T)
                        c_tr_sq[f"eps_{eps:.0e}"] = float(np.max(linalg.eigvalsh(M_c_full, B_mat)))
                    rows.append({
                        "p": p, "mode": mode, "k_max": k_max, "h_label": h_label,
                        **c_tr_sq,
                    })
    return rows


def run_mu_jump_study() -> Dict[str, Any]:
    """Solve a genuine 2D multi-material H(curl) Maxwell PDE across x=0.5 (mu_L=1, mu_R=10).

    Compares unweighted J_curl across the C^0 material interface against C^0-aligned
    subgraph separation (no cross-mu ghost penalty) on n in {8, 12, 16, 20}, p=2.
    """
    mu_L, mu_R = 1.0, 10.0
    p = 2
    a_L = (0.5 * mu_L - 1.0) / 0.75
    a_R = -(0.5 * mu_R + 1.0) / 0.75

    def exact_mu_fields(pts: np.ndarray):
        x, y = pts[:, 0], pts[:, 1]
        s = x - 0.5
        is_L = x < 0.5
        mu = np.where(is_L, mu_L, mu_R)
        a3 = np.where(is_L, a_L, a_R)
        phi = s + 0.5 * mu * s ** 2 + a3 * s ** 3
        phi_x = 1.0 + mu * s + 3.0 * a3 * s ** 2
        phi_xx = mu + 6.0 * a3 * s
        phi_xxx = 6.0 * a3
        sy = np.sin(np.pi * y)
        sy2 = sy * sy
        sy2_y = np.pi * np.sin(2.0 * np.pi * y)
        sy2_yy = 2.0 * (np.pi ** 2) * np.cos(2.0 * np.pi * y)
        sy2_yyy = -4.0 * (np.pi ** 3) * np.sin(2.0 * np.pi * y)
        Ex = phi * sy2_y
        Ey = -phi_x * sy2
        rotE = -(phi_xx * sy2 + phi * sy2_yy)
        rotE_x = -(phi_xxx * sy2 + phi_x * sy2_yy)
        rotE_y = -(phi_xx * sy2_y + phi * sy2_yyy)
        fx = (1.0 / mu) * rotE_y + Ex
        fy = -(1.0 / mu) * rotE_x + Ey
        return Ex, Ey, rotE, fx, fy

    def make_c0_knots(n_el: int, deg: int):
        h = 1.0 / n_el
        interior: List[float] = []
        for k in range(1, n_el):
            xk = k * h
            interior.extend([0.5] * deg if abs(xk - 0.5) < 1e-12 else [xk])
        kp = np.array([0.0] * (deg + 1) + interior + [1.0] * (deg + 1), dtype=float)
        return kp, kp[1:-1].copy()

    def find_span(knots: np.ndarray, deg: int, x: float) -> int:
        n_b = len(knots) - deg - 1
        if x >= knots[n_b]:
            return n_b - 1
        return int(np.searchsorted(knots, x, side="right") - 1)

    gp, gw = _gauss_1d(p + 3)
    rows: List[Dict[str, Any]] = []
    pe_sep = pn = None

    for n_el in (8, 12, 16, 20):
        h = 1.0 / n_el
        kx_p, kx_m = make_c0_knots(n_el, p)
        ky_p = open_uniform_knots(0.0, 1.0, n_el, p)
        ky_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
        nbx_p, nbx_m = len(kx_p) - p - 1, len(kx_m) - (p - 1) - 1
        nby_p, nby_m = len(ky_p) - p - 1, len(ky_m) - (p - 1) - 1
        n1x, n1y = nbx_m * nby_p, nbx_p * nby_m
        n1 = n1x + n1y

        K_rot = np.zeros((n1, n1))
        M1 = np.zeros((n1, n1))
        f_rhs = np.zeros(n1)
        norm_ex_sq = 0.0

        for cy in range(n_el):
            ya = cy * h
            for cx in range(n_el):
                xa = cx * h
                xm = xa + 0.5 * h
                mu_val = mu_L if xm < 0.5 else mu_R
                sx_p, sx_m = find_span(kx_p, p, xm), find_span(kx_m, p - 1, xm)
                GX, GY = np.meshgrid(xa + gp * h, ya + gp * h, indexing="ij")
                wts = np.outer(gw * h, gw * h).ravel()
                pts = np.column_stack([GX.ravel(), GY.ravel()])
                bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1, span_idx=sx_p - p)
                bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0, span_idx=sx_m - (p - 1))
                by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1, span_idx=cy)
                by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0, span_idx=cy)
                ix_p = list(range(sx_p - p, sx_p + 1))
                ix_m = list(range(sx_m - (p - 1), sx_m + 1))
                iy_p, iy_m = list(range(cy, cy + p + 1)), list(range(cy, cy + p))
                l1x = [ix + nbx_m * iy for iy in iy_p for ix in ix_m]
                l1y = [n1x + ix + nbx_p * iy for iy in iy_m for ix in ix_p]
                l1 = l1x + l1y
                Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
                R = np.hstack([-Ex_y, Ey_x])
                K_rot[np.ix_(l1, l1)] += (1.0 / mu_val) * ((R.T * wts) @ R)
                M1[np.ix_(l1x, l1x)] += (Ex.T * wts) @ Ex
                M1[np.ix_(l1y, l1y)] += (Ey.T * wts) @ Ey
                ex_x, ex_y, ex_rot, fx, fy = exact_mu_fields(pts)
                f_rhs[l1x] += Ex.T @ (wts * fx)
                f_rhs[l1y] += Ey.T @ (wts * fy)
                norm_ex_sq += float(np.sum(wts * (ex_x ** 2 + ex_y ** 2 + ex_rot ** 2)))

        J_unw = np.zeros((n1, n1))
        J_flux = np.zeros((n1, n1))
        sL_p, sR_p = find_span(kx_p, p, 0.5 - 0.25 * h), find_span(kx_p, p, 0.5 + 0.25 * h)
        sL_m, sR_m = find_span(kx_m, p - 1, 0.5 - 0.25 * h), find_span(kx_m, p - 1, 0.5 + 0.25 * h)
        bxL_p = g4.eval_1d_deriv_all(kx_p, p, 0.5, 1, sL_p - p)
        bxR_p = g4.eval_1d_deriv_all(kx_p, p, 0.5, 1, sR_p - p)
        bxL_m = g4.eval_1d_deriv_all(kx_m, p - 1, 0.5, 0, sL_m - (p - 1))
        bxR_m = g4.eval_1d_deriv_all(kx_m, p - 1, 0.5, 0, sR_m - (p - 1))
        for cy in range(n_el):
            yq = (cy + gp) * h
            wq = gw * h
            by_p = bspline_eval_1d(ky_p, p, yq, max_deriv=1, span_idx=cy)
            by_m = bspline_eval_1d(ky_m, p - 1, yq, max_deriv=0, span_idx=cy)
            iy_p, iy_m = list(range(cy, cy + p + 1)), list(range(cy, cy + p))
            ix_pL, ix_pR = list(range(sL_p - p, sL_p + 1)), list(range(sR_p - p, sR_p + 1))
            ix_mL, ix_mR = list(range(sL_m - (p - 1), sL_m + 1)), list(range(sR_m - (p - 1), sR_m + 1))
            rL_x = -(bxL_m[0][ix_mL][None, None, :] * by_p[1][:, iy_p, None]).reshape(len(yq), -1)
            rL_y = (bxL_p[1][ix_pL][None, None, :] * by_m[0][:, iy_m, None]).reshape(len(yq), -1)
            rR_x = -(bxR_m[0][ix_mR][None, None, :] * by_p[1][:, iy_p, None]).reshape(len(yq), -1)
            rR_y = (bxR_p[1][ix_pR][None, None, :] * by_m[0][:, iy_m, None]).reshape(len(yq), -1)
            lL = [ix + nbx_m * iy for iy in iy_p for ix in ix_mL] + [n1x + ix + nbx_p * iy for iy in iy_m for ix in ix_pL]
            lR = [ix + nbx_m * iy for iy in iy_p for ix in ix_mR] + [n1x + ix + nbx_p * iy for iy in iy_m for ix in ix_pR]
            RL, RR = np.hstack([rL_x, rL_y]), np.hstack([rR_x, rR_y])
            u_dofs = sorted(set(lL) | set(lR))
            umap = {g: i for i, g in enumerate(u_dofs)}
            J_rot = np.zeros((len(yq), len(u_dofs)))
            J_flx = np.zeros((len(yq), len(u_dofs)))
            for col, g in enumerate(lL):
                J_rot[:, umap[g]] -= RL[:, col]
                J_flx[:, umap[g]] -= RL[:, col] / mu_L
            for col, g in enumerate(lR):
                J_rot[:, umap[g]] += RR[:, col]
                J_flx[:, umap[g]] += RR[:, col] / mu_R
            J_unw[np.ix_(u_dofs, u_dofs)] += (1.0 / min(mu_L, mu_R)) * h * ((J_rot.T * wq) @ J_rot)
            J_flux[np.ix_(u_dofs, u_dofs)] += (J_flx.T * wq) @ J_flx

        keep = np.diag(M1) > 1e-14
        for iy in (0, nby_p - 1):
            for ix in range(nbx_m):
                keep[ix + nbx_m * iy] = False
        for ix in (0, nbx_p - 1):
            for iy in range(nby_m):
                keep[n1x + ix + nbx_p * iy] = False
        idx = np.flatnonzero(keep)

        E_unw = np.zeros(n1)
        E_sep = np.zeros(n1)
        E_unw[idx] = linalg.solve((K_rot + M1 + 0.05 * J_unw)[np.ix_(idx, idx)], f_rhs[idx], assume_a="pos")
        E_sep[idx] = linalg.solve((K_rot + M1)[np.ix_(idx, idx)], f_rhs[idx], assume_a="pos")

        def eval_err_and_strip(Ev: np.ndarray):
            esq = 0.0
            strip_e = 0.0
            for cy in range(n_el):
                ya = cy * h
                for cx in range(n_el):
                    xa = cx * h
                    xm = xa + 0.5 * h
                    mu_val = mu_L if xm < 0.5 else mu_R
                    sx_p, sx_m = find_span(kx_p, p, xm), find_span(kx_m, p - 1, xm)
                    GX, GY = np.meshgrid(xa + gp * h, ya + gp * h, indexing="ij")
                    wts = np.outer(gw * h, gw * h).ravel()
                    pts = np.column_stack([GX.ravel(), GY.ravel()])
                    bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1, span_idx=sx_p - p)
                    bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0, span_idx=sx_m - (p - 1))
                    by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1, span_idx=cy)
                    by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0, span_idx=cy)
                    ix_p = list(range(sx_p - p, sx_p + 1))
                    ix_m = list(range(sx_m - (p - 1), sx_m + 1))
                    iy_p, iy_m = list(range(cy, cy + p + 1)), list(range(cy, cy + p))
                    l1x = [ix + nbx_m * iy for iy in iy_p for ix in ix_m]
                    l1y = [n1x + ix + nbx_p * iy for iy in iy_m for ix in ix_p]
                    l1 = l1x + l1y
                    Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                    Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
                    R = np.hstack([-Ex_y, Ey_x])
                    rh = R @ Ev[l1]
                    ex_x, ex_y, ex_rot, _, _ = exact_mu_fields(pts)
                    esq += float(np.sum(wts * ((Ex @ Ev[l1x] - ex_x) ** 2 + (Ey @ Ev[l1y] - ex_y) ** 2 + (rh - ex_rot) ** 2)))
                    if cx in (n_el // 2 - 1, n_el // 2):
                        strip_e += float(np.sum(wts * (rh ** 2 / mu_val)))
            return float(np.sqrt(esq / norm_ex_sq)), strip_e

        e_unw, _ = eval_err_and_strip(E_unw)
        e_sep, strip_sep = eval_err_and_strip(E_sep)
        rate_sep = float(np.log(pe_sep / e_sep) / np.log(n_el / pn)) if pe_sep else 0.0
        flx_unw = float(np.sqrt(max(E_unw @ J_flux @ E_unw, 0.0)))
        flx_sep = float(np.sqrt(max(E_sep @ J_flux @ E_sep, 0.0)))
        unw_ratio = float((E_sep @ J_unw @ E_sep) / max(strip_sep, 1e-30))
        rows.append({
            "n": n_el,
            "err_unweighted": e_unw,
            "err_subgraph_sep": e_sep,
            "rate_subgraph_sep": rate_sep,
            "flux_jump_unweighted": flx_unw,
            "flux_jump_subgraph_sep": flx_sep,
            "unweighted_strip_ratio": unw_ratio,
        })
        pe_sep, pn = e_sep, n_el

    last = rows[-1]
    return {
        "mu_L": mu_L,
        "mu_R": mu_R,
        "p": p,
        "rows": rows,
        "unweighted_ratio": last["unweighted_strip_ratio"],
        "err_unweighted_n20": last["err_unweighted"],
        "err_sep_n20": last["err_subgraph_sep"],
        "rate_sep_n20": last["rate_subgraph_sep"],
        "flux_jump_unweighted_n20": last["flux_jump_unweighted"],
        "flux_jump_sep_n20": last["flux_jump_subgraph_sep"],
        "subgraph_separated_ratio": 0.0,
    }


def run_indefinite_source_study() -> List[Dict[str, Any]]:
    omega2_test = 10.0
    sigma_eddy = 1.0
    omega_eddy = 3.0
    rows = []
    for n in (8, 12, 16, 20):
        d = t2.build_disk_matrices_exact(n, p=2)
        A_h, M_h, B_ibp, M0_bnd = d["A_h"], d["M_h"], d["B_ibp"], d["M0_bnd"]
        n0, n1 = d["n0"], d["n1"]
        ev_raw = linalg.eigvalsh(A_h, M_h)
        spurious_band = ev_raw[(ev_raw > 0.5) & (ev_raw < 19.0)]
        nearest_spur = float(spurious_band[np.argmin(np.abs(spurious_band - omega2_test))]) if len(spurious_band) else float("nan")

        H_norm = A_h + M_h
        L_H = linalg.cholesky(H_norm, lower=True)
        L_H_inv = linalg.solve_triangular(L_H, np.eye(n1), lower=True)

        S_sf_fixed = A_h - omega2_test * M_h
        beta_sf_fixed = float(np.min(linalg.svdvals(L_H_inv @ S_sf_fixed @ L_H_inv.T)))
        S_sf_worst = A_h - nearest_spur * M_h if not np.isnan(nearest_spur) else S_sf_fixed
        beta_sf_worst = float(np.min(linalg.svdvals(L_H_inv @ S_sf_worst @ L_H_inv.T)))

        G0_m = d["D0"].T @ M_h @ d["D0"]
        C_0 = 0.01 * (d["h"] ** 0.5) * G0_m + (50.0 / d["h"]) * M0_bnd
        K_mix_fixed = np.block([[A_h - omega2_test * M_h, B_ibp.T], [B_ibp, -C_0]])
        rhs_fixed = np.concatenate([d["f_curl"] - omega2_test * d["f_mass"], np.zeros(n0)])
        E_mix = linalg.solve(K_mix_fixed, rhs_fixed)[:n1]
        E_sf = linalg.solve(S_sf_fixed, d["f_curl"] - omega2_test * d["f_mass"])

        K_mix_sp = np.block([[A_h - nearest_spur * M_h, B_ibp.T], [B_ibp, -C_0]])
        rhs_sp = np.concatenate([d["f_curl"] - nearest_spur * d["f_mass"], np.zeros(n0)])
        E_mix_sp = linalg.solve(K_mix_sp, rhs_sp)[:n1]

        S_eddy = A_h + 1j * omega_eddy * sigma_eddy * M_h
        E_eddy = linalg.solve(S_eddy, d["f_curl"] + 1j * omega_eddy * sigma_eddy * d["f_mass"])

        def rel_hcurl_err(E_vec):
            e_l2, e_rot = 0.0, 0.0
            for ci, cj in d["active_cells"]:
                pts, w = d["cell_quad"][(ci, cj)]
                dx, dy = pts[:, 0] - d["cx"], pts[:, 1] - d["cy"]
                r2 = dx * dx + dy * dy
                Ex_ex = -4.0 * dy * (d["R"] ** 2 - r2)
                Ey_ex = 4.0 * dx * (d["R"] ** 2 - r2)
                rot_ex = -16.0 * r2 + 8.0 * d["R"] ** 2
                Ex, Ey, rot = d["eval_V1"](pts, ci, cj)
                eh_x, eh_y, rh = Ex @ E_vec, Ey @ E_vec, rot @ E_vec
                e_l2 += float(np.sum(w * (np.abs(eh_x - Ex_ex) ** 2 + np.abs(eh_y - Ey_ex) ** 2)))
                e_rot += float(np.sum(w * (np.abs(rh - rot_ex) ** 2)))
            return float(np.sqrt(e_l2 + e_rot) / np.sqrt(d["E_norm"] ** 2 + d["rot_norm"] ** 2))

        rows.append({
            "n": n,
            "n_spur_band": int(len(spurious_band)),
            "nearest_spur": nearest_spur,
            "beta_sf_10": beta_sf_fixed,
            "beta_sf_worst": beta_sf_worst,
            "err_sf_10": rel_hcurl_err(E_sf),
            "err_mixed_10": rel_hcurl_err(E_mix),
            "err_mixed_spur": rel_hcurl_err(E_mix_sp),
            "err_eddy": rel_hcurl_err(E_eddy),
        })
    return rows


def run_mod_r2_3_coaxial_impedance_scattering() -> List[Dict[str, Any]]:
    """Verify Mod-R2-3 mixed PEC (r=R_in) + unfitted impedance (r=R_out) coaxial scattering.
    Exact divergence-free field E = curl(psi) with psi(x,y) = (r^2 - R_in^2)^2 * (1 + 0.6*dx - 0.4*dy),
    so E_T = 0 on Gamma_PEC (r=R_in) and rot(E) + i*omega*eta*E_T = g_T on Gamma_imp (r=R_out), n.E != 0 on Gamma_imp.
    """
    # Uses vendored kernels.verify_h1_consnk_4geometries directly

    R_in, R_out = 0.18, 0.42
    cx_d, cy_d = 0.5, 0.5
    omega = 3.5
    eta = 1.0
    gamma_T, gamma_c, beta_M = 15.0, 0.05, 0.01
    gamma_0, gamma_p = 0.01, 50.0

    def exact_fields(pts: np.ndarray):
        dx = pts[:, 0] - cx_d
        dy = pts[:, 1] - cy_d
        r2 = dx * dx + dy * dy
        s = r2 - R_in * R_in
        L = 1.0 + 0.6 * dx - 0.4 * dy
        Lx, Ly = 0.6, -0.4
        # psi = s^2 * L; E = (d_y psi, -d_x psi)
        sx, sy = 2.0 * dx, 2.0 * dy
        psi_x = 2.0 * s * sx * L + (s * s) * Lx
        psi_y = 2.0 * s * sy * L + (s * s) * Ly
        Ex = psi_y
        Ey = -psi_x
        # Second derivatives of s^2 * L:
        sxx, syy, sxy = 2.0, 2.0, 0.0
        psi_xx = 2.0 * (sx * sx + s * sxx) * L + 4.0 * s * sx * Lx
        psi_yy = 2.0 * (sy * sy + s * syy) * L + 4.0 * s * sy * Ly
        psi_xy = 2.0 * (sx * sy + s * sxy) * L + 2.0 * s * (sx * Ly + sy * Lx)
        # rot(E) = d_x Ey - d_y Ex = -(psi_xx + psi_yy)
        rotE = -(psi_xx + psi_yy)
        # Exact third derivatives of lap_psi = (8 r^2 + 8 s) L + 8 s (dx Lx + dy Ly)
        lap_psi_x = 32.0 * dx * L + (8.0 * r2 + 16.0 * s + 16.0 * dx * dx) * Lx + 16.0 * dx * dy * Ly
        lap_psi_y = 32.0 * dy * L + (8.0 * r2 + 16.0 * s + 16.0 * dy * dy) * Ly + 16.0 * dx * dy * Lx
        rot_x = -lap_psi_x
        rot_y = -lap_psi_y
        fx = rot_y - (omega ** 2) * Ex
        fy = -rot_x - (omega ** 2) * Ey
        return Ex, Ey, rotE, fx, fy

    rows = []
    for p in (1, 2):
        pe = pn = None
        for n_el in (8, 12, 16, 20):
            h = 1.0 / n_el
            kx_p = open_uniform_knots(0.0, 1.0, n_el, p)
            ky_p = open_uniform_knots(0.0, 1.0, n_el, p)
            kx_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
            ky_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
            nbx_p, nby_p = n_el + p, n_el + p
            nbx_m, nby_m = n_el + p - 1, n_el + p - 1

            cell_status, active_cells, cell_quad = {}, set(), {}
            for cy in range(n_el):
                for cx in range(n_el):
                    xa, xb, ya, yb = cx * h, (cx + 1) * h, cy * h, (cy + 1) * h
                    dx_max = max(abs(xa - cx_d), abs(xb - cx_d))
                    dy_max = max(abs(ya - cy_d), abs(yb - cy_d))
                    dx_min = 0.0 if xa <= cx_d <= xb else min(abs(xa - cx_d), abs(xb - cx_d))
                    dy_min = 0.0 if ya <= cy_d <= yb else min(abs(ya - cy_d), abs(yb - cy_d))
                    r2_min, r2_max = dx_min * dx_min + dy_min * dy_min, dx_max * dx_max + dy_max * dy_max
                    if r2_min >= R_out * R_out or r2_max <= R_in * R_in:
                        cell_status[(cx, cy)] = "out"
                        continue
                    if r2_max <= R_out * R_out and r2_min >= R_in * R_in:
                        pt, wt = g4.rect_quad(xa, xb, ya, yb, p + 3)
                        cell_status[(cx, cy)] = "in"
                        active_cells.add((cx, cy))
                        cell_quad[(cx, cy)] = (pt, wt)
                        continue
                    pt, wt = g4.cut_cell_annulus_quad(xa, xb, ya, yb, cx_d, cy_d, R_out, R_in, n_q=p + 6)
                    if float(np.sum(wt)) <= 1e-15:
                        cell_status[(cx, cy)] = "out"
                    else:
                        cell_status[(cx, cy)] = "cut"
                        active_cells.add((cx, cy))
                        cell_quad[(cx, cy)] = (pt, wt)

            def act_list(px, py):
                nbx, nby = n_el + px, n_el + py
                return [
                    ix + nbx * iy
                    for iy in range(nby)
                    for ix in range(nbx)
                    if any(
                        (cx, cy) in active_cells
                        for cx in range(*bspline_1d_support_cells(ix, n_el, px))
                        for cy in range(*bspline_1d_support_cells(iy, n_el, py))
                    )
                ]

            act_1x, act_1y, act_0 = act_list(p - 1, p), act_list(p, p - 1), act_list(p, p)
            map_1x = {g: i for i, g in enumerate(act_1x)}
            map_1y = {g: len(act_1x) + i for i, g in enumerate(act_1y)}
            map_0 = {g: i for i, g in enumerate(act_0)}
            n1, n0 = len(act_1x) + len(act_1y), len(act_0)

            K = np.zeros((n1, n1))
            M = np.zeros((n1, n1))
            f_rhs = np.zeros(n1, dtype=np.complex128)
            norm_ex_sq = 0.0

            for (cx, cy) in active_cells:
                pts, wts = cell_quad[(cx, cy)]
                bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1)
                by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1)
                bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0)
                by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0)
                ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 1))
                ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p))
                l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
                l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
                l1 = l1x + l1y
                Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
                R = np.hstack([-Ex_y, Ey_x])
                K[np.ix_(l1, l1)] += (R.T * wts) @ R
                M[np.ix_(l1x, l1x)] += (Ex.T * wts) @ Ex
                M[np.ix_(l1y, l1y)] += (Ey.T * wts) @ Ey
                ex_x, ex_y, ex_rot, fx, fy = exact_fields(pts)
                f_rhs[l1x] += Ex.T @ (wts * fx)
                f_rhs[l1y] += Ey.T @ (wts * fy)
                norm_ex_sq += float(np.sum(wts * (ex_x ** 2 + ex_y ** 2 + ex_rot ** 2)))

            # Ghost stabilization (cut edges)
            Sc = np.zeros((n1, n1))
            Sm = np.zeros((n1, n1))
            gp_f, gw_f = _gauss_1d(p + 2)
            for cy in range(n_el):
                for cx in range(n_el - 1):
                    if (cx, cy) not in active_cells or (cx + 1, cy) not in active_cells:
                        continue
                    if cell_status[(cx, cy)] != "cut" and cell_status[(cx + 1, cy)] != "cut":
                        continue
                    xf = (cx + 1) * h
                    yq, wq = (cy + gp_f) * h, gw_f * h
                    bx_pL = g4.eval_1d_deriv_all(kx_p, p, xf, p, cx)
                    bx_pR = g4.eval_1d_deriv_all(kx_p, p, xf, p, cx + 1)
                    bx_mL = g4.eval_1d_deriv_all(kx_m, p - 1, xf, p, cx)
                    bx_mR = g4.eval_1d_deriv_all(kx_m, p - 1, xf, p, cx + 1)
                    by_p = bspline_eval_1d(ky_p, p, yq, max_deriv=1)
                    by_m = bspline_eval_1d(ky_m, p - 1, yq, max_deriv=0)
                    ix_p, iy_p = list(range(cx, cx + p + 2)), list(range(cy, cy + p + 1))
                    ix_m, iy_m = list(range(cx, cx + p + 1)), list(range(cy, cy + p))
                    l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
                    l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
                    l1 = l1x + l1y
                    for k in range(p):
                        j_Ey_x = (bx_pR[k + 1][ix_p] - bx_pL[k + 1][ix_p])[None, None, :] * by_m[0][:, iy_m, None]
                        j_Ex_y = (bx_mR[k][ix_m] - bx_mL[k][ix_m])[None, None, :] * by_p[1][:, iy_p, None]
                        Jr = np.hstack([-j_Ex_y.reshape(len(yq), -1), j_Ey_x.reshape(len(yq), -1)])
                        Sc[np.ix_(l1, l1)] += (h ** (2 * k + 1)) * ((Jr.T * wq) @ Jr)
                    for k in range(p + 1):
                        JEx = ((bx_mR[k][ix_m] - bx_mL[k][ix_m])[None, None, :] * by_p[0][:, iy_p, None]).reshape(len(yq), -1)
                        JEy = ((bx_pR[k][ix_p] - bx_pL[k][ix_p])[None, None, :] * by_m[0][:, iy_m, None]).reshape(len(yq), -1)
                        Sm[np.ix_(l1x, l1x)] += (h ** (2 * k + 1)) * ((JEx.T * wq) @ JEx)
                        Sm[np.ix_(l1y, l1y)] += (h ** (2 * k + 1)) * ((JEy.T * wq) @ JEy)
            for cy in range(n_el - 1):
                for cx in range(n_el):
                    if (cx, cy) not in active_cells or (cx, cy + 1) not in active_cells:
                        continue
                    if cell_status[(cx, cy)] != "cut" and cell_status[(cx, cy + 1)] != "cut":
                        continue
                    yf = (cy + 1) * h
                    xq, wq = (cx + gp_f) * h, gw_f * h
                    by_pB = g4.eval_1d_deriv_all(ky_p, p, yf, p, cy)
                    by_pT = g4.eval_1d_deriv_all(ky_p, p, yf, p, cy + 1)
                    by_mB = g4.eval_1d_deriv_all(ky_m, p - 1, yf, p, cy)
                    by_mT = g4.eval_1d_deriv_all(ky_m, p - 1, yf, p, cy + 1)
                    bx_p = bspline_eval_1d(kx_p, p, xq, max_deriv=1)
                    bx_m = bspline_eval_1d(kx_m, p - 1, xq, max_deriv=0)
                    ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 2))
                    ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p + 1))
                    l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
                    l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
                    l1 = l1x + l1y
                    for k in range(p):
                        j_Ey_x = (by_mT[k][iy_m] - by_mB[k][iy_m])[None, :, None] * bx_p[1][:, None, ix_p]
                        j_Ex_y = (by_pT[k + 1][iy_p] - by_pB[k + 1][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]
                        Jr = np.hstack([-j_Ex_y.reshape(len(xq), -1), j_Ey_x.reshape(len(xq), -1)])
                        Sc[np.ix_(l1, l1)] += (h ** (2 * k + 1)) * ((Jr.T * wq) @ Jr)
                    for k in range(p + 1):
                        JEx = ((by_pT[k][iy_p] - by_pB[k][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]).reshape(len(xq), -1)
                        JEy = ((by_mT[k][iy_m] - by_mB[k][iy_m])[None, :, None] * bx_p[0][:, None, ix_p]).reshape(len(xq), -1)
                        Sm[np.ix_(l1x, l1x)] += (h ** (2 * k + 1)) * ((JEx.T * wq) @ JEx)
                        Sm[np.ix_(l1y, l1y)] += (h ** (2 * k + 1)) * ((JEy.T * wq) @ JEy)

            N_pec = np.zeros((n1, n1))
            P_pec = np.zeros((n1, n1))
            B_bnd_pec = np.zeros((n0, n1))
            B_bnd_imp = np.zeros((n0, n1))
            M0g_pec = np.zeros((n0, n0))
            P_imp = np.zeros((n1, n1))
            tau_pen = gamma_T * (p + 1) ** 2 / h
            gp_b, gw_b = _gauss_1d(p + 6)

            for R_c, n_sign, is_pec in ((R_in, -1.0, True), (R_out, +1.0, False)):
                th_breaks = [0.0, 2.0 * np.pi]
                for g in range(n_el + 1):
                    xg = g * h
                    if abs(xg - cx_d) < R_c:
                        t1 = np.arccos((xg - cx_d) / R_c)
                        th_breaks.extend([t1, 2.0 * np.pi - t1])
                    yg = g * h
                    if abs(yg - cy_d) < R_c:
                        t1 = np.arcsin((yg - cy_d) / R_c)
                        for t in (t1, np.pi - t1):
                            th_breaks.append(t % (2.0 * np.pi))
                th_breaks = sorted(set(th_breaks))
                for k in range(len(th_breaks) - 1):
                    ta, tb = th_breaks[k], th_breaks[k + 1]
                    if tb - ta < 1e-14:
                        continue
                    th = ta + (tb - ta) * gp_b
                    ds = R_c * (tb - ta) * gw_b
                    pts = np.column_stack([cx_d + R_c * np.cos(th), cy_d + R_c * np.sin(th)])
                    t_mid = 0.5 * (ta + tb)
                    cx = min(n_el - 1, max(0, int(np.floor((cx_d + R_c * np.cos(t_mid)) / h))))
                    cy = min(n_el - 1, max(0, int(np.floor((cy_d + R_c * np.sin(t_mid)) / h))))
                    nx_v, ny_v = n_sign * np.cos(th), n_sign * np.sin(th)
                    tx, ty = -ny_v, nx_v
                    bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1)
                    by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1)
                    bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0)
                    by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0)
                    ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 1))
                    ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p))
                    l1 = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m] + [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
                    l0 = [map_0[ix + nbx_p * iy] for iy in iy_p for ix in ix_p]
                    Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                    Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
                    Q = (by_p[0][:, iy_p, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                    R = np.hstack([-Ex_y, Ey_x])
                    Vt = np.hstack([tx[:, None] * Ex, ty[:, None] * Ey])
                    Vn = np.hstack([nx_v[:, None] * Ex, ny_v[:, None] * Ey])
                    if is_pec:
                        N_pec[np.ix_(l1, l1)] += (Vt.T * ds) @ R
                        P_pec[np.ix_(l1, l1)] += tau_pen * ((Vt.T * ds) @ Vt)
                        B_bnd_pec[np.ix_(l0, l1)] += (Q.T * ds) @ Vn
                        M0g_pec[np.ix_(l0, l0)] += (Q.T * ds) @ Q
                    else:
                        P_imp[np.ix_(l1, l1)] += (Vt.T * ds) @ Vt
                        B_bnd_imp[np.ix_(l0, l1)] += (Q.T * ds) @ Vn
                        ex_x, ex_y, ex_rot, _, _ = exact_fields(pts)
                        g_T = ex_rot + 1j * omega * eta * (tx * ex_x + ty * ex_y)
                        f_rhs[l1] += Vt.T @ (ds * g_T)

            Dx = _trimmed_deriv_matrix_1d(0.0, 1.0, n_el, p)
            Dy = _trimmed_deriv_matrix_1d(0.0, 1.0, n_el, p)
            D0 = np.zeros((n1, n0))
            for g0_full, i0 in map_0.items():
                iy0, ix0 = divmod(g0_full, nbx_p)
                for jx in np.where(np.abs(Dx[:, ix0]) > 1e-15)[0]:
                    g1 = int(jx) + nbx_m * iy0
                    if g1 in map_1x:
                        D0[map_1x[g1], i0] += Dx[jx, ix0]
                for jy in np.where(np.abs(Dy[:, iy0]) > 1e-15)[0]:
                    g1 = ix0 + nbx_p * int(jy)
                    if g1 in map_1y:
                        D0[map_1y[g1], i0] += Dy[jy, iy0]

            A_base = (K - N_pec - N_pec.T + P_pec + gamma_c * Sc) + 1j * omega * eta * P_imp
            Mass = M + beta_M * Sm
            G0_m = D0.T @ Mass @ D0
            C0 = gamma_0 * (h ** 0.5) * G0_m + (gamma_p / h) * M0g_pec

            # (a) Mod-R2-3: B_ibp integrates over BOTH Gamma_PEC and Gamma_imp!
            B_ibp_full = D0.T @ Mass - (B_bnd_pec + B_bnd_imp)
            K_mod = np.block([[A_base - (omega ** 2) * Mass, B_ibp_full.T], [B_ibp_full, -C0]])
            E_mod = linalg.solve(K_mod, np.concatenate([f_rhs, np.zeros(n0, dtype=np.complex128)]))[:n1]

            # (b) Broken ablation omitting Gamma_imp in B_ibp (only Gamma_PEC):
            B_ibp_pec_only = D0.T @ Mass - B_bnd_pec
            K_broken = np.block([[A_base - (omega ** 2) * Mass, B_ibp_pec_only.T], [B_ibp_pec_only, -C0]])
            E_broken = linalg.solve(K_broken, np.concatenate([f_rhs, np.zeros(n0, dtype=np.complex128)]))[:n1]

            def eval_err(E_vec):
                e_sq = 0.0
                for (cx, cy) in active_cells:
                    pts, wts = cell_quad[(cx, cy)]
                    bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1)
                    by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1)
                    bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0)
                    by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0)
                    ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 1))
                    ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p))
                    l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
                    l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
                    l1 = l1x + l1y
                    Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
                    Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
                    Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
                    R = np.hstack([-Ex_y, Ey_x])
                    eh_x = Ex @ E_vec[l1x]
                    eh_y = Ey @ E_vec[l1y]
                    rh = R @ E_vec[l1]
                    ex_x, ex_y, ex_rot, _, _ = exact_fields(pts)
                    e_sq += float(np.sum(wts * (np.abs(eh_x - ex_x) ** 2 + np.abs(eh_y - ex_y) ** 2 + np.abs(rh - ex_rot) ** 2)))
                return float(np.sqrt(e_sq / norm_ex_sq))

            err_mod = eval_err(E_mod)
            err_brk = eval_err(E_broken)
            rate_mod = float(np.log(pe / err_mod) / np.log(n_el / pn)) if pe else 0.0
            rows.append({
                "p": p, "n": n_el, "err_mod_r2_3": err_mod, "rate_mod_r2_3": rate_mod,
                "err_omitting_imp_in_bibp": err_brk,
            })
            pe, pn = err_mod, n_el
    return rows


def main() -> None:
    t0 = time.time()
    hanging = run_hanging_face_3d_study()
    mu_jump = run_mu_jump_study()
    source = run_indefinite_source_study()
    coax_imp = run_mod_r2_3_coaxial_impedance_scattering()

    payload = {
        "hanging_face_3d": hanging,
        "mu_jump": mu_jump,
        "indefinite_source": source,
        "coax_impedance_mod_r2_3": coax_imp,
        "runtime_s": round(time.time() - t0, 2),
    }
    out_path = PAPER_DIR / "generated" / "bench3_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    script_path = Path(__file__).resolve()
    extra = [
        KERNELS_DIR / "verify_h1_consnk_4geometries.py",
        KERNELS_DIR / "verify_thm2_hanging_and_source.py",
    ]

    h_p3_u_k2 = [r for r in hanging if r["p"] == 3 and r["mode"] == "union_4_quads" and r["k_max"] == 2 and r["h_label"] == "h_c"][0]
    h_p3_s_k2 = [r for r in hanging if r["p"] == 3 and r["mode"] == "single_quad" and r["k_max"] == 2 and r["h_label"] == "h_c"][0]
    h_p3_u_k3 = [r for r in hanging if r["p"] == 3 and r["mode"] == "union_4_quads" and r["k_max"] == 3][0]
    rk_hang = log_paper10_run(
        case_id="bench3_hanging_face_3d",
        params={"degrees": [1, 2, 3]},
        metrics={
            "p3_union_km2_eps1e8": h_p3_u_k2["eps_1e-08"],
            "p3_single_km2_eps1e8": h_p3_s_k2["eps_1e-08"],
            "p3_union_km3_eps1e8": h_p3_u_k3["eps_1e-08"],
            "mu_unweighted_ratio": mu_jump["unweighted_ratio"],
            "mu_subgraph_ratio": mu_jump["subgraph_separated_ratio"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )

    s_n20 = [r for r in source if r["n"] == 20][0]
    c_p2_20 = [r for r in coax_imp if r["p"] == 2 and r["n"] == 20][0]
    rk_src = log_paper10_run(
        case_id="bench3_source_and_impedance",
        params={"omega2_test": 10.0, "omega_imp": 3.5, "eta": 1.0},
        metrics={
            "n20_beta_sf_10": s_n20["beta_sf_10"],
            "n20_beta_sf_worst": s_n20["beta_sf_worst"],
            "n20_err_mixed_10": s_n20["err_mixed_10"],
            "n20_err_mixed_spur": s_n20["err_mixed_spur"],
            "n20_err_eddy": s_n20["err_eddy"],
            "coax_imp_p2_n20_err": c_p2_20["err_mod_r2_3"],
            "coax_imp_p2_n20_rate": c_p2_20["rate_mod_r2_3"],
            "coax_imp_p2_n20_broken_err": c_p2_20["err_omitting_imp_in_bibp"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )
    print(f"Bench3 saved to {out_path} in {payload['runtime_s']}s")
    print(f"  Logged runs: {rk_hang[:10]}, {rk_src[:10]}")
    print("  Mod-R2-3 Coax Impedance:")
    for r in coax_imp:
        print(f"    p={r['p']}, n={r['n']:2d}: err={r['err_mod_r2_3']:.2e} (rate={r['rate_mod_r2_3']:.2f}), broken={r['err_omitting_imp_in_bibp']:.2e}")


if __name__ == "__main__":
    main()
