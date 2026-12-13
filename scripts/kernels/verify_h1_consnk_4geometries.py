r"""Master Round 2 Route A' Archived Numerical Verification Gate:
H^1-Regularized Singularity-Consistent Nitsche-Kikuchi (H1-ConsNK-Sing) vs. Dual H-Field
across all four benchmark geometries with exact quadrature:
  1. Unfitted circular PEC disk R = 0.41 (p = 1, 2, 3; n up to 48)
  2. Unfitted baffled PEC cavity [0,1]^2 \ ([0, 0.55] x {0.523}) (r^{-1/2} tip; p = 1, 2; n = 8..32)
  3. Unfitted shifted L-shaped PEC resonator (r^{-1/3} corner; p = 1, 2; n = 10..48)
  4. Unfitted coaxial PEC annulus 0.18 < r < 0.42 (b_0(Gamma)=2, b_1(Omega,Gamma)=1; p = 1, 2; n = 12..32)
  5. Discrete DtN gradient-block escape rates on disk (b_0=1), baffled cavity, and coaxial annulus (b_0=2).

Single universal parameter set across ALL geometries and degrees:
  gamma_T = 15.0, gamma_c = 0.05, beta_M = 0.01,
  c_0(p_h, q_h) = gamma_0 * h^{1/2} * m_h(grad p_h, grad q_h)
                + (gamma_p / h) * <p_h, q_h>_{Gamma_PEC}
                + sum_{x_s in S_sing} (gamma_s / h) * <p_h, q_h>_{Gamma_PEC cap B_h(x_s)}
  with gamma_0 = 0.01, gamma_p = 50.0, gamma_s = 5.0e4 (active only when S_sing is non-empty).
"""

from __future__ import annotations

import sys
import time
import numpy as np
from scipy import linalg
from scipy.optimize import brentq
from scipy.special import jn, yn, jvp, yvp, jnp_zeros, jn_zeros

from .dthb import open_uniform_knots, bspline_1d_support_cells, bspline_eval_1d
from .exact_graph import _gauss_1d
from .p2_complex import _trimmed_deriv_matrix_1d

UNIVERSAL_PARAMS = dict(
    gamma_T=15.0, gamma_c=0.05, beta_M=0.01,
    gamma_0=0.01, gamma_p=50.0, gamma_s=5.0e4,
)


def eval_1d_deriv_all(k, p, x_val, max_d, span_idx):
    b = bspline_eval_1d(k, p, np.array([x_val]), max_deriv=min(max_d, p), span_idx=span_idx)
    nb = len(k) - p - 1
    return [b[d][0] if d < len(b) else np.zeros(nb) for d in range(max_d + 1)]


def rect_quad(xa, xb, ya, yb, n_q):
    if xb - xa <= 1e-15 or yb - ya <= 1e-15:
        return np.zeros((0, 2)), np.zeros(0)
    gp, gw = _gauss_1d(n_q)
    xq, wx = xa + (xb - xa) * gp, (xb - xa) * gw
    yq, wy = ya + (yb - ya) * gp, (yb - ya) * gw
    X, Y = np.meshgrid(xq, yq)
    W = np.outer(wy, wx)
    return np.column_stack([X.ravel(), Y.ravel()]), W.ravel()


def seg_quad(x0, y0, x1, y1, n_q):
    L = np.hypot(x1 - x0, y1 - y0)
    if L <= 1e-15:
        return np.zeros((0, 2)), np.zeros(0)
    gp, gw = _gauss_1d(n_q)
    pts = np.column_stack([x0 + (x1 - x0) * gp, y0 + (y1 - y0) * gp])
    return pts, L * gw


def solve_h1_consnk_lowest(A, Mass, B_ibp, C0, n_eigs=10):
    """Exact SPD Schur complement solver (zero drop_tol) returning lowest eigenvalues."""
    C0s = 0.5 * (C0 + C0.T)
    L = linalg.cholesky(C0s, lower=True)
    Y = linalg.solve_triangular(L, B_ibp, lower=True)
    A_eff = A + Y.T @ Y
    A_eff = 0.5 * (A_eff + A_eff.T)
    n_dim = A_eff.shape[0]
    hi = min(n_dim - 1, max(n_eigs - 1, 0))
    ev = linalg.eigvalsh(A_eff, Mass, subset_by_index=[0, hi])
    return ev, A_eff


def solve_grad_block_lowest(A_eff, Mass, D0, n_eigs=4):
    """Compute lowest eigenvalues of (A_eff, Mass) restricted to grad(V_h^0)."""
    U, s, _ = linalg.svd(D0, full_matrices=False)
    r = int(np.sum(s > 1e-11 * s[0]))
    Q = U[:, :r]
    Ag = Q.T @ A_eff @ Q
    Ag = 0.5 * (Ag + Ag.T)
    Mg = Q.T @ Mass @ Q
    Mg = 0.5 * (Mg + Mg.T)
    hi = min(r - 1, n_eigs - 1)
    return linalg.eigvalsh(Ag, Mg, subset_by_index=[0, hi])


# ==============================================================================
# GEOMETRY 1 & 4: CIRCULAR DISK AND COAXIAL ANNULUS (EXACT POLAR QUADRATURE)
# ==============================================================================

def _y_subinterval_quad(ya, yb, x0, x1, cx_d, cy_d, R_out, R_in, n_q):
    gp, gw = _gauss_1d(n_q)
    R_map = None
    if R_in > 0.0 and (abs(abs(ya - cy_d) - R_in) < 1e-9 or abs(abs(yb - cy_d) - R_in) < 1e-9):
        if max(abs(ya - cy_d), abs(yb - cy_d)) <= R_in + 1e-14:
            R_map = R_in
    if R_map is None and (abs(abs(ya - cy_d) - R_out) < 1e-9 or abs(abs(yb - cy_d) - R_out) < 1e-9):
        R_map = R_out

    if R_map is not None:
        sa = np.clip((ya - cy_d) / R_map, -1.0, 1.0)
        sb = np.clip((yb - cy_d) / R_map, -1.0, 1.0)
        ta, tb = np.arcsin(sa), np.arcsin(sb)
        th_q = ta + (tb - ta) * gp
        dth = (tb - ta) * gw
        yq = cy_d + R_map * np.sin(th_q)
        wy = R_map * np.cos(th_q) * dth
    else:
        yq = ya + (yb - ya) * gp
        wy = (yb - ya) * gw

    pts_l, wts_l = [], []
    for iy, yv in enumerate(yq):
        dy = yv - cy_d
        rem_out = R_out * R_out - dy * dy
        if rem_out <= 0.0:
            continue
        dx_out = np.sqrt(rem_out)
        xa_out, xb_out = max(x0, cx_d - dx_out), min(x1, cx_d + dx_out)
        if xb_out - xa_out <= 1e-15:
            continue
        rem_in = R_in * R_in - dy * dy if R_in > 0.0 else -1.0
        if rem_in > 0.0:
            dx_in = np.sqrt(rem_in)
            spans = [
                (xa_out, min(xb_out, cx_d - dx_in)),
                (max(xa_out, cx_d + dx_in), xb_out),
            ]
        else:
            spans = [(xa_out, xb_out)]
        for sa_x, sb_x in spans:
            if sb_x - sa_x <= 1e-15:
                continue
            xq = sa_x + (sb_x - sa_x) * gp
            wx = (sb_x - sa_x) * gw
            pts_l.append(np.column_stack([xq, np.full_like(xq, yv)]))
            wts_l.append(wx * wy[iy])
    if not pts_l:
        return np.zeros((0, 2)), np.zeros(0)
    return np.vstack(pts_l), np.concatenate(wts_l)


def cut_cell_annulus_quad(x0, x1, y0, y1, cx_d, cy_d, R_out, R_in=0.0, n_q=8):
    y_breaks = [y0, y1]
    radii = [R_out] + ([R_in] if R_in > 0.0 else [])
    for R in radii:
        for xv in (x0, x1):
            rem = R * R - (xv - cx_d) ** 2
            if rem > 0.0:
                dy = np.sqrt(rem)
                for yv in (cy_d - dy, cy_d + dy):
                    if y0 + 1e-14 < yv < y1 - 1e-14:
                        y_breaks.append(yv)
        for yv in (cy_d - R, cy_d + R):
            if y0 + 1e-14 < yv < y1 - 1e-14:
                y_breaks.append(yv)
    y_breaks = sorted(set(y_breaks))
    pts_l, wts_l = [], []
    for k in range(len(y_breaks) - 1):
        ya, yb = y_breaks[k], y_breaks[k + 1]
        if yb - ya < 1e-15:
            continue
        pt, wt = _y_subinterval_quad(ya, yb, x0, x1, cx_d, cy_d, R_out, R_in, n_q)
        if len(pt):
            pts_l.append(pt)
            wts_l.append(wt)
    if not pts_l:
        return np.zeros((0, 2)), np.zeros(0)
    return np.vstack(pts_l), np.concatenate(wts_l)


def assemble_circular_domain(n_el, p, R_out, R_in=0.0, gamma_T=15.0, gamma_c=0.05, beta_M=0.01):
    cx_d, cy_d = 0.5, 0.5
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
            r2_min = dx_min * dx_min + dy_min * dy_min
            r2_max = dx_max * dx_max + dy_max * dy_max
            if r2_min >= R_out * R_out or (R_in > 0.0 and r2_max <= R_in * R_in):
                cell_status[(cx, cy)] = "out"
                continue
            if r2_max <= R_out * R_out and (R_in == 0.0 or r2_min >= R_in * R_in):
                pt, wt = rect_quad(xa, xb, ya, yb, p + 2)
                cell_status[(cx, cy)] = "in"
                active_cells.add((cx, cy))
                cell_quad[(cx, cy)] = (pt, wt)
                continue
            pt, wt = cut_cell_annulus_quad(xa, xb, ya, yb, cx_d, cy_d, R_out, R_in, n_q=p + 6)
            if float(np.sum(wt)) <= 1e-15:
                cell_status[(cx, cy)] = "out"
            else:
                cell_status[(cx, cy)] = "cut"
                active_cells.add((cx, cy))
                cell_quad[(cx, cy)] = (pt, wt)

    act_1x = [
        ix + nbx_m * iy
        for iy in range(nby_p)
        for ix in range(nbx_m)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p - 1))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p))
        )
    ]
    act_1y = [
        ix + nbx_p * iy
        for iy in range(nby_m)
        for ix in range(nbx_p)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p - 1))
        )
    ]
    act_0 = [
        ix + nbx_p * iy
        for iy in range(nby_p)
        for ix in range(nbx_p)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p))
        )
    ]

    map_1x = {g: i for i, g in enumerate(act_1x)}
    map_1y = {g: len(act_1x) + i for i, g in enumerate(act_1y)}
    map_0 = {g: i for i, g in enumerate(act_0)}
    n1 = len(act_1x) + len(act_1y)
    n0 = len(act_0)

    K = np.zeros((n1, n1))
    M = np.zeros((n1, n1))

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
        Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
        Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
        Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
        Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
        l1 = l1x + l1y
        R = np.hstack([-Ex_y, Ey_x])
        K[np.ix_(l1, l1)] += (R.T * wts) @ R
        M[np.ix_(l1x, l1x)] += (Ex.T * wts) @ Ex
        M[np.ix_(l1y, l1y)] += (Ey.T * wts) @ Ey

    N = np.zeros((n1, n1))
    P = np.zeros((n1, n1))
    B_bnd = np.zeros((n0, n1))
    M0g = np.zeros((n0, n0))
    tau_pen = gamma_T * (p + 1) ** 2 / h
    gp_b, gw_b = _gauss_1d(p + 6)

    bnd_circles = [(R_out, +1.0)] + ([(R_in, -1.0)] if R_in > 0.0 else [])
    for R_c, n_sign in bnd_circles:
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
            xm, ym = cx_d + R_c * np.cos(t_mid), cy_d + R_c * np.sin(t_mid)
            cx = min(n_el - 1, max(0, int(np.floor(xm / h))))
            cy = min(n_el - 1, max(0, int(np.floor(ym / h))))

            nx_v, ny_v = n_sign * np.cos(th), n_sign * np.sin(th)
            tx, ty = -ny_v, nx_v

            bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1)
            by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1)
            bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0)
            by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0)

            ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 1))
            ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p))

            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l0 = [map_0[ix + nbx_p * iy] for iy in iy_p for ix in ix_p]
            l1 = l1x + l1y

            Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
            Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
            Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
            Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
            Q = (by_p[0][:, iy_p, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)

            R_mat = np.hstack([-Ex_y, Ey_x])
            Vt = np.hstack([tx[:, None] * Ex, ty[:, None] * Ey])
            Vn = np.hstack([nx_v[:, None] * Ex, ny_v[:, None] * Ey])
            N[np.ix_(l1, l1)] += (Vt.T * ds) @ R_mat
            P[np.ix_(l1, l1)] += tau_pen * ((Vt.T * ds) @ Vt)
            B_bnd[np.ix_(l0, l1)] += (Q.T * ds) @ Vn
            M0g[np.ix_(l0, l0)] += (Q.T * ds) @ Q

    Sc = np.zeros((n1, n1))
    Sm = np.zeros((n1, n1))
    gp_f, gw_f = _gauss_1d(p + 2)
    for cy in range(n_el):
        for cx in range(n_el - 1):
            cL, cR = (cx, cy), (cx + 1, cy)
            if cL not in active_cells or cR not in active_cells:
                continue
            if cell_status[cL] != "cut" and cell_status[cR] != "cut":
                continue
            xf = (cx + 1) * h
            yq, wq = (cy + gp_f) * h, gw_f * h
            bx_p_L = eval_1d_deriv_all(kx_p, p, xf, p, cx)
            bx_p_R = eval_1d_deriv_all(kx_p, p, xf, p, cx + 1)
            bx_m_L = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx)
            bx_m_R = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx + 1)
            by_p = bspline_eval_1d(ky_p, p, yq, max_deriv=1)
            by_m = bspline_eval_1d(ky_m, p - 1, yq, max_deriv=0)

            ix_p, iy_p = list(range(cx, cx + p + 2)), list(range(cy, cy + p + 1))
            ix_m, iy_m = list(range(cx, cx + p + 1)), list(range(cy, cy + p))
            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l1 = l1x + l1y
            for k in range(p):
                j_Ey_x = (bx_p_R[k + 1][ix_p] - bx_p_L[k + 1][ix_p])[None, None, :] * by_m[0][:, iy_m, None]
                j_Ex_y = (bx_m_R[k][ix_m] - bx_m_L[k][ix_m])[None, None, :] * by_p[1][:, iy_p, None]
                J_rot = np.hstack([-j_Ex_y.reshape(len(yq), -1), j_Ey_x.reshape(len(yq), -1)])
                Sc[np.ix_(l1, l1)] += (h ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                J_Ex = ((bx_m_R[k][ix_m] - bx_m_L[k][ix_m])[None, None, :] * by_p[0][:, iy_p, None]).reshape(len(yq), -1)
                J_Ey = ((bx_p_R[k][ix_p] - bx_p_L[k][ix_p])[None, None, :] * by_m[0][:, iy_m, None]).reshape(len(yq), -1)
                Sm[np.ix_(l1x, l1x)] += (h ** (2 * k + 1)) * ((J_Ex.T * wq) @ J_Ex)
                Sm[np.ix_(l1y, l1y)] += (h ** (2 * k + 1)) * ((J_Ey.T * wq) @ J_Ey)

    for cy in range(n_el - 1):
        for cx in range(n_el):
            cB, cT = (cx, cy), (cx, cy + 1)
            if cB not in active_cells or cT not in active_cells:
                continue
            if cell_status[cB] != "cut" and cell_status[cT] != "cut":
                continue
            yf = (cy + 1) * h
            xq, wq = (cx + gp_f) * h, gw_f * h
            by_p_B = eval_1d_deriv_all(ky_p, p, yf, p, cy)
            by_p_T = eval_1d_deriv_all(ky_p, p, yf, p, cy + 1)
            by_m_B = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy)
            by_m_T = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy + 1)
            bx_p = bspline_eval_1d(kx_p, p, xq, max_deriv=1)
            bx_m = bspline_eval_1d(kx_m, p - 1, xq, max_deriv=0)

            ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 2))
            ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p + 1))
            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l1 = l1x + l1y
            for k in range(p):
                j_Ey_x = (by_m_T[k][iy_m] - by_m_B[k][iy_m])[None, :, None] * bx_p[1][:, None, ix_p]
                j_Ex_y = (by_p_T[k + 1][iy_p] - by_p_B[k + 1][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]
                J_rot = np.hstack([-j_Ex_y.reshape(len(xq), -1), j_Ey_x.reshape(len(xq), -1)])
                Sc[np.ix_(l1, l1)] += (h ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                J_Ex = ((by_p_T[k][iy_p] - by_p_B[k][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]).reshape(len(xq), -1)
                J_Ey = ((by_m_T[k][iy_m] - by_m_B[k][iy_m])[None, :, None] * bx_p[0][:, None, ix_p]).reshape(len(xq), -1)
                Sm[np.ix_(l1x, l1x)] += (h ** (2 * k + 1)) * ((J_Ex.T * wq) @ J_Ex)
                Sm[np.ix_(l1y, l1y)] += (h ** (2 * k + 1)) * ((J_Ey.T * wq) @ J_Ey)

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

    e1x = np.zeros(n1)
    e1x[: len(act_1x)] = 1.0
    green_err = float(np.max(np.abs((D0.T @ M - B_bnd) @ e1x)))

    A = np.zeros_like(K)
    A += K
    A -= N
    A -= N.T
    A += P
    A += gamma_c * Sc
    A = 0.5 * (A + A.T)

    Mass = np.zeros_like(M)
    Mass += M
    Mass += beta_M * Sm
    Mass = 0.5 * (Mass + Mass.T)

    B_ibp = D0.T @ Mass - B_bnd
    G0_m = D0.T @ Mass @ D0

    AH = np.zeros_like(K)
    AH += K
    AH += gamma_c * Sc
    AH = 0.5 * (AH + AH.T)

    return dict(
        h=h, n1=n1, n0=n0, A=A, AH=AH, Mass=Mass, B_ibp=B_ibp, D0=D0,
        M0g=M0g, G0_m=G0_m, green_err=green_err,
    )


def exact_coax_modes(R1, R2):
    te_vals, tm_vals = [], []
    ks = np.linspace(0.2, 25.0, 2000)
    for m in range(6):
        f_te = lambda k: jvp(m, k * R1) * yvp(m, k * R2) - jvp(m, k * R2) * yvp(m, k * R1)
        f_tm = lambda k: jn(m, k * R1) * yn(m, k * R2) - jn(m, k * R2) * yn(m, k * R1)
        mult = 1 if m == 0 else 2
        for fn, out in ((f_te, te_vals), (f_tm, tm_vals)):
            vals = fn(ks)
            for i in range(len(ks) - 1):
                if vals[i] * vals[i + 1] < 0:
                    r = brentq(fn, ks[i], ks[i + 1], xtol=1e-13)
                    out.extend([r * r] * mult)
    return sorted(te_vals), sorted(tm_vals)


# ==============================================================================
# GEOMETRY 2: UNFITTED BAFFLED PEC CAVITY (D-THB GRAPH DIVERSIFICATION)
# ==============================================================================

def assemble_baffled_cavity(n_el, p, x_tip=0.55, y_baf=0.523, gamma_T=15.0, gamma_c=0.05, beta_M=0.01):
    h = 1.0 / n_el
    kx_p = open_uniform_knots(0.0, 1.0, n_el, p)
    ky_p = open_uniform_knots(0.0, 1.0, n_el, p)
    kx_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
    ky_m = open_uniform_knots(0.0, 1.0, n_el, p - 1)
    nbx_p, nby_p = n_el + p, n_el + p
    nbx_m, nby_m = n_el + p - 1, n_el + p - 1

    cy_b = int(np.floor(y_baf / h))
    cx_tip = int(np.floor(x_tip / h))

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
    edges = []

    def add_edge(v1, v2, orient, coord):
        if v2 not in adj[v1]:
            adj[v1].add(v2)
            adj[v2].add(v1)
            cut = (v1[2] != 0) or (v2[2] != 0) or (v1[:2] == (cx_tip, cy_b)) or (v2[:2] == (cx_tip, cy_b))
            edges.append((v1, v2, orient, coord, cut))

    for cy in range(n_el):
        for cx in range(n_el - 1):
            vl, vr = cell_to_verts[(cx, cy)], cell_to_verts[(cx + 1, cy)]
            xf = (cx + 1) * h
            if len(vl) == 1 and len(vr) == 1:
                add_edge(vl[0], vr[0], "x", (cx, cy, xf))
            elif len(vl) == 2 and len(vr) == 2:
                add_edge(vl[0], vr[0], "x", (cx, cy, xf))
                add_edge(vl[1], vr[1], "x", (cx, cy, xf))
            elif len(vl) == 2 and len(vr) == 1:
                add_edge(vl[0], vr[0], "x", (cx, cy, xf))
                add_edge(vl[1], vr[0], "x", (cx, cy, xf))

    for cy in range(n_el - 1):
        for cx in range(n_el):
            vb, vt = cell_to_verts[(cx, cy)], cell_to_verts[(cx, cy + 1)]
            yf = (cy + 1) * h
            if len(vb) == 1 and len(vt) == 1:
                add_edge(vb[0], vt[0], "y", (cx, cy, yf))
            elif len(vb) == 2 and len(vt) == 1:
                add_edge(vb[1], vt[0], "y", (cx, cy, yf))
            elif len(vb) == 1 and len(vt) == 2:
                add_edge(vb[0], vt[0], "y", (cx, cy, yf))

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
                    comp = set()
                    stack = [v0]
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
    n0, n1x, n1y = len(dofs_0), len(dofs_1x), len(dofs_1y)
    n1 = n1x + n1y

    Dx = _trimmed_deriv_matrix_1d(0.0, 1.0, n_el, p)
    Dy = _trimmed_deriv_matrix_1d(0.0, 1.0, n_el, p)
    D0 = np.zeros((n1, n0))
    by_idx_1x, by_idx_1y = {}, {}
    for g, (ix, iy, comp) in enumerate(dofs_1x):
        by_idx_1x.setdefault((ix, iy), []).append((g, comp))
    for g, (ix, iy, comp) in enumerate(dofs_1y):
        by_idx_1y.setdefault((ix, iy), []).append((g, comp))

    for g0, (ix0, iy0, comp0) in enumerate(dofs_0):
        for jx in np.where(np.abs(Dx[:, ix0]) > 1e-15)[0]:
            for g1, comp1 in by_idx_1x[(int(jx), iy0)]:
                if comp1.issubset(comp0):
                    D0[g1, g0] += Dx[jx, ix0]
        for jy in np.where(np.abs(Dy[:, iy0]) > 1e-15)[0]:
            for g1, comp1 in by_idx_1y[(ix0, int(jy))]:
                if comp1.issubset(comp0):
                    D0[n1x + g1, g0] += Dy[jy, iy0]

    def eval_on_vertex(v, pts, max_deriv=1):
        bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=min(max_deriv, p))
        by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=min(max_deriv, p))
        bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=min(max_deriv, p - 1))
        by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=min(max_deriv, p - 1))
        nq = len(pts)

        idx0 = [g for g, _, _ in cmap_0[v]]
        Q = np.zeros((nq, len(idx0)))
        Qx = np.zeros_like(Q)
        Qy = np.zeros_like(Q)
        for loc, (_, ix, iy) in enumerate(cmap_0[v]):
            Q[:, loc] = bx_p[0][:, ix] * by_p[0][:, iy]
            if max_deriv >= 1:
                Qx[:, loc] = bx_p[1][:, ix] * by_p[0][:, iy]
                Qy[:, loc] = bx_p[0][:, ix] * by_p[1][:, iy]

        idx1x = [g for g, _, _ in cmap_1x[v]]
        Ex = np.zeros((nq, len(idx1x)))
        Ex_y = np.zeros_like(Ex)
        for loc, (_, ix, iy) in enumerate(cmap_1x[v]):
            Ex[:, loc] = bx_m[0][:, ix] * by_p[0][:, iy]
            if max_deriv >= 1:
                Ex_y[:, loc] = bx_m[0][:, ix] * by_p[1][:, iy]

        idx1y = [n1x + g for g, _, _ in cmap_1y[v]]
        Ey = np.zeros((nq, len(idx1y)))
        Ey_x = np.zeros_like(Ey)
        for loc, (_, ix, iy) in enumerate(cmap_1y[v]):
            Ey[:, loc] = bx_p[0][:, ix] * by_m[0][:, iy]
            if max_deriv >= 1:
                Ey_x[:, loc] = bx_p[1][:, ix] * by_m[0][:, iy]

        return idx0, Q, Qx, Qy, idx1x, Ex, Ex_y, idx1y, Ey, Ey_x

    K = np.zeros((n1, n1))
    M = np.zeros((n1, n1))
    N = np.zeros((n1, n1))
    P = np.zeros((n1, n1))
    B_bnd = np.zeros((n0, n1))
    M0g = np.zeros((n0, n0))
    M_sing = np.zeros((n0, n0))
    G0_vol = np.zeros((n0, n0))
    M0_vol = np.zeros((n0, n0))

    for v in verts:
        cx, cy, side = v
        xa, xb, ya, yb = cx * h, (cx + 1) * h, cy * h, (cy + 1) * h
        if side == -1:
            yb = y_baf
        elif side == +1:
            ya = y_baf
        if cy == cy_b and cx == cx_tip:
            pts_l, wts_l = [], []
            for rx0, rx1 in ((xa, x_tip), (x_tip, xb)):
                for ry0, ry1 in ((ya, y_baf), (y_baf, yb)):
                    pt, wt = rect_quad(rx0, rx1, ry0, ry1, p + 2)
                    pts_l.append(pt)
                    wts_l.append(wt)
            pts, wts = np.vstack(pts_l), np.concatenate(wts_l)
        else:
            pts, wts = rect_quad(xa, xb, ya, yb, p + 2)

        idx0, Q, Qx, Qy, idx1x, Ex, Ex_y, idx1y, Ey, Ey_x = eval_on_vertex(v, pts, max_deriv=1)
        idx1 = idx1x + idx1y
        R = np.hstack([-Ex_y, Ey_x])
        K[np.ix_(idx1, idx1)] += (R.T * wts) @ R
        M[np.ix_(idx1x, idx1x)] += (Ex.T * wts) @ Ex
        M[np.ix_(idx1y, idx1y)] += (Ey.T * wts) @ Ey
        G0_vol[np.ix_(idx0, idx0)] += (Qx.T * wts) @ Qx + (Qy.T * wts) @ Qy
        M0_vol[np.ix_(idx0, idx0)] += (Q.T * wts) @ Q

    tau_pen = gamma_T * (p + 1) ** 2 / h

    def add_bnd_seg(v, x0, y0, x1, y1, nx_v, ny_v, is_baffle=False):
        tx, ty = -ny_v, nx_v
        pts, ds = seg_quad(x0, y0, x1, y1, p + 3)
        if len(pts) == 0:
            return
        idx0, Q, _, _, idx1x, Ex, Ex_y, idx1y, Ey, Ey_x = eval_on_vertex(v, pts, max_deriv=1)
        idx1 = idx1x + idx1y
        R = np.hstack([-Ex_y, Ey_x])
        Vt = np.hstack([tx * Ex, ty * Ey])
        Vn = np.hstack([nx_v * Ex, ny_v * Ey])
        N[np.ix_(idx1, idx1)] += (Vt.T * ds) @ R
        P[np.ix_(idx1, idx1)] += tau_pen * ((Vt.T * ds) @ Vt)
        B_bnd[np.ix_(idx0, idx1)] += (Q.T * ds) @ Vn
        M0g[np.ix_(idx0, idx0)] += (Q.T * ds) @ Q
        if is_baffle:
            # Local O(h) tip collar [x_tip - h, x_tip] on both sides
            xa_s = max(min(x0, x1), x_tip - h)
            xb_s = min(max(x0, x1), x_tip)
            if xb_s > xa_s + 1e-14:
                pts_s, ds_s = seg_quad(xa_s, y_baf, xb_s, y_baf, p + 3)
                idx0_s, Q_s, _, _, _, _, _, _, _, _ = eval_on_vertex(v, pts_s, max_deriv=0)
                M_sing[np.ix_(idx0_s, idx0_s)] += (Q_s.T * ds_s) @ Q_s

    for cx in range(n_el):
        add_bnd_seg(cell_to_verts[(cx, 0)][0], cx * h, 0.0, (cx + 1) * h, 0.0, 0.0, -1.0)
        add_bnd_seg(cell_to_verts[(cx, n_el - 1)][-1], (cx + 1) * h, 1.0, cx * h, 1.0, 0.0, 1.0)
    for cy in range(n_el):
        if cy == cy_b and 0 < cx_tip:
            add_bnd_seg((0, cy, -1), 0.0, y_baf, 0.0, cy * h, -1.0, 0.0)
            add_bnd_seg((0, cy, +1), 0.0, (cy + 1) * h, 0.0, y_baf, -1.0, 0.0)
        else:
            add_bnd_seg((0, cy, 0), 0.0, (cy + 1) * h, 0.0, cy * h, -1.0, 0.0)
        add_bnd_seg((n_el - 1, cy, 0), 1.0, cy * h, 1.0, (cy + 1) * h, 1.0, 0.0)

    for cx in range(cx_tip):
        add_bnd_seg((cx, cy_b, -1), cx * h, y_baf, (cx + 1) * h, y_baf, 0.0, 1.0, is_baffle=True)
        add_bnd_seg((cx, cy_b, +1), (cx + 1) * h, y_baf, cx * h, y_baf, 0.0, -1.0, is_baffle=True)
    add_bnd_seg((cx_tip, cy_b, 0), cx_tip * h, y_baf, x_tip, y_baf, 0.0, 1.0, is_baffle=True)
    add_bnd_seg((cx_tip, cy_b, 0), x_tip, y_baf, cx_tip * h, y_baf, 0.0, -1.0, is_baffle=True)

    Sc = np.zeros((n1, n1))
    Sm = np.zeros((n1, n1))
    gp_f, gw_f = _gauss_1d(p + 2)
    for v1, v2, orient, coord, is_cut in edges:
        if not is_cut:
            continue
        d1x_u = sorted(set(g for g, _, _ in cmap_1x[v1]) | set(g for g, _, _ in cmap_1x[v2]))
        d1y_u = sorted(set(n1x + g for g, _, _ in cmap_1y[v1]) | set(n1x + g for g, _, _ in cmap_1y[v2]))
        m1x = {g: i for i, g in enumerate(d1x_u)}
        m1y = {g: i for i, g in enumerate(d1y_u)}
        m1_all = d1x_u + d1y_u
        if orient == "x":
            cx_l, cy_f, xf = coord
            yq, wq = (cy_f + gp_f) * h, gw_f * h
            bx_p_L = eval_1d_deriv_all(kx_p, p, xf, p, cx_l)
            bx_p_R = eval_1d_deriv_all(kx_p, p, xf, p, cx_l + 1)
            bx_m_L = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx_l)
            bx_m_R = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx_l + 1)
            by_p = bspline_eval_1d(ky_p, p, yq, max_deriv=1)
            by_m = bspline_eval_1d(ky_m, p - 1, yq, max_deriv=0)
            for k in range(p):
                J_rot = np.zeros((len(yq), len(m1_all)))
                for g, ix, iy in cmap_1x[v2]:
                    J_rot[:, m1x[g]] += -bx_m_R[k][ix] * by_p[1][:, iy]
                for g, ix, iy in cmap_1x[v1]:
                    J_rot[:, m1x[g]] -= -bx_m_L[k][ix] * by_p[1][:, iy]
                for g, ix, iy in cmap_1y[v2]:
                    J_rot[:, len(d1x_u) + m1y[n1x + g]] += bx_p_R[k + 1][ix] * by_m[0][:, iy]
                for g, ix, iy in cmap_1y[v1]:
                    J_rot[:, len(d1x_u) + m1y[n1x + g]] -= bx_p_L[k + 1][ix] * by_m[0][:, iy]
                Sc[np.ix_(m1_all, m1_all)] += (h ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                Jx = np.zeros((len(yq), len(d1x_u)))
                for g, ix, iy in cmap_1x[v2]:
                    Jx[:, m1x[g]] += bx_m_R[k][ix] * by_p[0][:, iy]
                for g, ix, iy in cmap_1x[v1]:
                    Jx[:, m1x[g]] -= bx_m_L[k][ix] * by_p[0][:, iy]
                Sm[np.ix_(d1x_u, d1x_u)] += (h ** (2 * k + 1)) * ((Jx.T * wq) @ Jx)
                Jy = np.zeros((len(yq), len(d1y_u)))
                for g, ix, iy in cmap_1y[v2]:
                    Jy[:, m1y[n1x + g]] += bx_p_R[k][ix] * by_m[0][:, iy]
                for g, ix, iy in cmap_1y[v1]:
                    Jy[:, m1y[n1x + g]] -= bx_p_L[k][ix] * by_m[0][:, iy]
                Sm[np.ix_(d1y_u, d1y_u)] += (h ** (2 * k + 1)) * ((Jy.T * wq) @ Jy)
        else:
            cx_f, cy_b_e, yf = coord
            xq, wq = (cx_f + gp_f) * h, gw_f * h
            by_p_B = eval_1d_deriv_all(ky_p, p, yf, p, cy_b_e)
            by_p_T = eval_1d_deriv_all(ky_p, p, yf, p, cy_b_e + 1)
            by_m_B = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy_b_e)
            by_m_T = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy_b_e + 1)
            bx_p = bspline_eval_1d(kx_p, p, xq, max_deriv=1)
            bx_m = bspline_eval_1d(kx_m, p - 1, xq, max_deriv=0)
            for k in range(p):
                J_rot = np.zeros((len(xq), len(m1_all)))
                for g, ix, iy in cmap_1x[v2]:
                    J_rot[:, m1x[g]] += -by_p_T[k + 1][iy] * bx_m[0][:, ix]
                for g, ix, iy in cmap_1x[v1]:
                    J_rot[:, m1x[g]] -= -by_p_B[k + 1][iy] * bx_m[0][:, ix]
                for g, ix, iy in cmap_1y[v2]:
                    J_rot[:, len(d1x_u) + m1y[n1x + g]] += by_m_T[k][iy] * bx_p[1][:, ix]
                for g, ix, iy in cmap_1y[v1]:
                    J_rot[:, len(d1x_u) + m1y[n1x + g]] -= by_m_B[k][iy] * bx_p[1][:, ix]
                Sc[np.ix_(m1_all, m1_all)] += (h ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                Jx = np.zeros((len(xq), len(d1x_u)))
                for g, ix, iy in cmap_1x[v2]:
                    Jx[:, m1x[g]] += by_p_T[k][iy] * bx_m[0][:, ix]
                for g, ix, iy in cmap_1x[v1]:
                    Jx[:, m1x[g]] -= by_p_B[k][iy] * bx_m[0][:, ix]
                Sm[np.ix_(d1x_u, d1x_u)] += (h ** (2 * k + 1)) * ((Jx.T * wq) @ Jx)
                Jy = np.zeros((len(xq), len(d1y_u)))
                for g, ix, iy in cmap_1y[v2]:
                    Jy[:, m1y[n1x + g]] += by_m_T[k][iy] * bx_p[0][:, ix]
                for g, ix, iy in cmap_1y[v1]:
                    Jy[:, m1y[n1x + g]] -= by_m_B[k][iy] * bx_p[0][:, ix]
                Sm[np.ix_(d1y_u, d1y_u)] += (h ** (2 * k + 1)) * ((Jy.T * wq) @ Jy)

    A = np.zeros_like(K)
    A += K
    A -= N
    A -= N.T
    A += P
    A += gamma_c * Sc
    A = 0.5 * (A + A.T)

    Mass = np.zeros_like(M)
    Mass += M
    Mass += beta_M * Sm
    Mass = 0.5 * (Mass + Mass.T)

    B_ibp = D0.T @ Mass - B_bnd
    G0_m = D0.T @ Mass @ D0
    e_const = np.zeros(n1)
    e_const[:n1x] = 1.0
    green_err = float(np.max(np.abs((D0.T @ M - B_bnd) @ e_const)))

    return dict(
        h=h, A=A, Mass=Mass, B_ibp=B_ibp, D0=D0, M0g=M0g, M_sing=M_sing,
        G0_m=G0_m, G0_vol=G0_vol, M0_vol=M0_vol, green_err=green_err,
    )


# ==============================================================================
# GEOMETRY 3: UNFITTED SHIFTED L-SHAPED RESONATOR (FAST LOCAL ASSEMBLY)
# ==============================================================================

def assemble_lshape_fast(n_el, p, box=(-1.13, 1.07, -1.11, 1.09), gamma_T=15.0, gamma_c=0.05, beta_M=0.01):
    x_min, x_max, y_min, y_max = box
    Lx, Ly = x_max - x_min, y_max - y_min
    hx, hy = Lx / n_el, Ly / n_el
    h = 0.5 * (hx + hy)
    kx_p = open_uniform_knots(x_min, x_max, n_el, p)
    ky_p = open_uniform_knots(y_min, y_max, n_el, p)
    kx_m = open_uniform_knots(x_min, x_max, n_el, p - 1)
    ky_m = open_uniform_knots(y_min, y_max, n_el, p - 1)
    nbx_p, nby_p = n_el + p, n_el + p
    nbx_m, nby_m = n_el + p - 1, n_el + p - 1
    rects = [(-1.0, 0.0, -1.0, 1.0), (0.0, 1.0, 0.0, 1.0)]

    cell_status, active_cells, cell_quad = {}, set(), {}
    for cy in range(n_el):
        for cx in range(n_el):
            xa, xb = x_min + cx * hx, x_min + (cx + 1) * hx
            ya, yb = y_min + cy * hy, y_min + (cy + 1) * hy
            pts_l, wts_l = [], []
            for rx0, rx1, ry0, ry1 in rects:
                ix0, ix1 = max(xa, rx0), min(xb, rx1)
                iy0, iy1 = max(ya, ry0), min(yb, ry1)
                if ix1 - ix0 > 1e-14 and iy1 - iy0 > 1e-14:
                    pt, wt = rect_quad(ix0, ix1, iy0, iy1, p + 2)
                    pts_l.append(pt)
                    wts_l.append(wt)
            if not pts_l:
                cell_status[(cx, cy)] = "out"
            else:
                pts, wts = np.vstack(pts_l), np.concatenate(wts_l)
                active_cells.add((cx, cy))
                cell_quad[(cx, cy)] = (pts, wts)
                cell_status[(cx, cy)] = "in" if abs(float(np.sum(wts)) - hx * hy) <= 1e-12 * hx * hy else "cut"

    act_1x = [
        ix + nbx_m * iy
        for iy in range(nby_p)
        for ix in range(nbx_m)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p - 1))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p))
        )
    ]
    act_1y = [
        ix + nbx_p * iy
        for iy in range(nby_m)
        for ix in range(nbx_p)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p - 1))
        )
    ]
    act_0 = [
        ix + nbx_p * iy
        for iy in range(nby_p)
        for ix in range(nbx_p)
        if any(
            (cx, cy) in active_cells
            for cx in range(*bspline_1d_support_cells(ix, n_el, p))
            for cy in range(*bspline_1d_support_cells(iy, n_el, p))
        )
    ]
    map_1x = {g: i for i, g in enumerate(act_1x)}
    map_1y = {g: len(act_1x) + i for i, g in enumerate(act_1y)}
    map_0 = {g: i for i, g in enumerate(act_0)}
    n1, n0 = len(act_1x) + len(act_1y), len(act_0)

    K = np.zeros((n1, n1))
    M = np.zeros((n1, n1))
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
        Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
        Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
        Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
        Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
        l1 = l1x + l1y
        R = np.hstack([-Ex_y, Ey_x])
        K[np.ix_(l1, l1)] += (R.T * wts) @ R
        M[np.ix_(l1x, l1x)] += (Ex.T * wts) @ Ex
        M[np.ix_(l1y, l1y)] += (Ey.T * wts) @ Ey

    segs = [
        (-1.0, -1.0, 0.0, -1.0, 0.0, -1.0),
        (0.0, -1.0, 0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0, 0.0, 0.0, -1.0),
        (1.0, 0.0, 1.0, 1.0, 1.0, 0.0),
        (1.0, 1.0, -1.0, 1.0, 0.0, 1.0),
        (-1.0, 1.0, -1.0, -1.0, -1.0, 0.0),
    ]
    x_grid = [x_min + i * hx for i in range(n_el + 1)]
    y_grid = [y_min + i * hy for i in range(n_el + 1)]
    N = np.zeros((n1, n1))
    P = np.zeros((n1, n1))
    B_bnd = np.zeros((n0, n1))
    M0g = np.zeros((n0, n0))
    M_sing = np.zeros((n0, n0))
    tau_pen = gamma_T * (p + 1) ** 2 / h
    gp_b, gw_b = _gauss_1d(p + 3)

    for x0, y0, x1, y1, nx_v, ny_v in segs:
        tx, ty = -ny_v, nx_v
        ts = [0.0, 1.0]
        if abs(x1 - x0) > 1e-14:
            ts += [(xg - x0) / (x1 - x0) for xg in x_grid if 1e-13 < (xg - x0) / (x1 - x0) < 1.0 - 1e-13]
            if y0 == 0.0 and x0 == 0.0:
                ts.append(min(1.0, h / (x1 - x0)))
        if abs(y1 - y0) > 1e-14:
            ts += [(yg - y0) / (y1 - y0) for yg in y_grid if 1e-13 < (yg - y0) / (y1 - y0) < 1.0 - 1e-13]
            if x0 == 0.0 and y1 == 0.0:
                ts.append(max(0.0, (-h - y0) / (y1 - y0)))
        ts = sorted(set(t for t in ts if 0.0 <= t <= 1.0))
        for k in range(len(ts) - 1):
            ta, tb = ts[k], ts[k + 1]
            if tb - ta < 1e-14:
                continue
            px0, py0 = x0 + ta * (x1 - x0), y0 + ta * (y1 - y0)
            px1, py1 = x0 + tb * (x1 - x0), y0 + tb * (y1 - y0)
            pts, ds = seg_quad(px0, py0, px1, py1, p + 3)
            xm, ym = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
            cx = min(n_el - 1, max(0, int(np.floor((xm - x_min - 1e-12 * nx_v) / hx))))
            cy = min(n_el - 1, max(0, int(np.floor((ym - y_min - 1e-12 * ny_v) / hy))))
            bx_p = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1)
            by_p = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1)
            bx_m = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0)
            by_m = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0)
            ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 1))
            ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p))
            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l0 = [map_0[ix + nbx_p * iy] for iy in iy_p for ix in ix_p]
            l1 = l1x + l1y
            Ex = (by_p[0][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
            Ex_y = (by_p[1][:, iy_p, None] * bx_m[0][:, None, ix_m]).reshape(len(pts), -1)
            Ey = (by_m[0][:, iy_m, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
            Ey_x = (by_m[0][:, iy_m, None] * bx_p[1][:, None, ix_p]).reshape(len(pts), -1)
            Q = (by_p[0][:, iy_p, None] * bx_p[0][:, None, ix_p]).reshape(len(pts), -1)
            R = np.hstack([-Ex_y, Ey_x])
            Vt = np.hstack([tx * Ex, ty * Ey])
            Vn = np.hstack([nx_v * Ex, ny_v * Ey])
            N[np.ix_(l1, l1)] += (Vt.T * ds) @ R
            P[np.ix_(l1, l1)] += tau_pen * ((Vt.T * ds) @ Vt)
            B_bnd[np.ix_(l0, l1)] += (Q.T * ds) @ Vn
            M0g[np.ix_(l0, l0)] += (Q.T * ds) @ Q
            if np.hypot(xm, ym) < 1.05 * h and ((x0 == 0.0 and x1 == 0.0) or (y0 == 0.0 and y1 == 0.0)):
                M_sing[np.ix_(l0, l0)] += (Q.T * ds) @ Q

    Sc = np.zeros((n1, n1))
    Sm = np.zeros((n1, n1))
    gp_f, gw_f = _gauss_1d(p + 2)
    for cy in range(n_el):
        for cx in range(n_el - 1):
            cL, cR = (cx, cy), (cx + 1, cy)
            if cL not in active_cells or cR not in active_cells:
                continue
            if cell_status[cL] != "cut" and cell_status[cR] != "cut":
                continue
            xf = x_min + (cx + 1) * hx
            yq, wq = y_min + (cy + gp_f) * hy, gw_f * hy
            bx_p_L = eval_1d_deriv_all(kx_p, p, xf, p, cx)
            bx_p_R = eval_1d_deriv_all(kx_p, p, xf, p, cx + 1)
            bx_m_L = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx)
            bx_m_R = eval_1d_deriv_all(kx_m, p - 1, xf, p, cx + 1)
            by_p = bspline_eval_1d(ky_p, p, yq, max_deriv=1)
            by_m = bspline_eval_1d(ky_m, p - 1, yq, max_deriv=0)
            ix_p, iy_p = list(range(cx, cx + p + 2)), list(range(cy, cy + p + 1))
            ix_m, iy_m = list(range(cx, cx + p + 1)), list(range(cy, cy + p))
            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l1 = l1x + l1y
            for k in range(p):
                j_Ey_x = (bx_p_R[k + 1][ix_p] - bx_p_L[k + 1][ix_p])[None, None, :] * by_m[0][:, iy_m, None]
                j_Ex_y = (bx_m_R[k][ix_m] - bx_m_L[k][ix_m])[None, None, :] * by_p[1][:, iy_p, None]
                J_rot = np.hstack([-j_Ex_y.reshape(len(yq), -1), j_Ey_x.reshape(len(yq), -1)])
                Sc[np.ix_(l1, l1)] += (hx ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                J_Ex = ((bx_m_R[k][ix_m] - bx_m_L[k][ix_m])[None, None, :] * by_p[0][:, iy_p, None]).reshape(len(yq), -1)
                J_Ey = ((bx_p_R[k][ix_p] - bx_p_L[k][ix_p])[None, None, :] * by_m[0][:, iy_m, None]).reshape(len(yq), -1)
                Sm[np.ix_(l1x, l1x)] += (hx ** (2 * k + 1)) * ((J_Ex.T * wq) @ J_Ex)
                Sm[np.ix_(l1y, l1y)] += (hx ** (2 * k + 1)) * ((J_Ey.T * wq) @ J_Ey)

    for cy in range(n_el - 1):
        for cx in range(n_el):
            cB, cT = (cx, cy), (cx, cy + 1)
            if cB not in active_cells or cT not in active_cells:
                continue
            if cell_status[cB] != "cut" and cell_status[cT] != "cut":
                continue
            yf = y_min + (cy + 1) * hy
            xq, wq = x_min + (cx + gp_f) * hx, gw_f * hx
            by_p_B = eval_1d_deriv_all(ky_p, p, yf, p, cy)
            by_p_T = eval_1d_deriv_all(ky_p, p, yf, p, cy + 1)
            by_m_B = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy)
            by_m_T = eval_1d_deriv_all(ky_m, p - 1, yf, p, cy + 1)
            bx_p = bspline_eval_1d(kx_p, p, xq, max_deriv=1)
            bx_m = bspline_eval_1d(kx_m, p - 1, xq, max_deriv=0)
            ix_p, iy_p = list(range(cx, cx + p + 1)), list(range(cy, cy + p + 2))
            ix_m, iy_m = list(range(cx, cx + p)), list(range(cy, cy + p + 1))
            l1x = [map_1x[ix + nbx_m * iy] for iy in iy_p for ix in ix_m]
            l1y = [map_1y[ix + nbx_p * iy] for iy in iy_m for ix in ix_p]
            l1 = l1x + l1y
            for k in range(p):
                j_Ey_x = (by_m_T[k][iy_m] - by_m_B[k][iy_m])[None, :, None] * bx_p[1][:, None, ix_p]
                j_Ex_y = (by_p_T[k + 1][iy_p] - by_p_B[k + 1][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]
                J_rot = np.hstack([-j_Ex_y.reshape(len(xq), -1), j_Ey_x.reshape(len(xq), -1)])
                Sc[np.ix_(l1, l1)] += (hy ** (2 * k + 1)) * ((J_rot.T * wq) @ J_rot)
            for k in range(p + 1):
                J_Ex = ((by_p_T[k][iy_p] - by_p_B[k][iy_p])[None, :, None] * bx_m[0][:, None, ix_m]).reshape(len(xq), -1)
                J_Ey = ((by_m_T[k][iy_m] - by_m_B[k][iy_m])[None, :, None] * bx_p[0][:, None, ix_p]).reshape(len(xq), -1)
                Sm[np.ix_(l1x, l1x)] += (hy ** (2 * k + 1)) * ((J_Ex.T * wq) @ J_Ex)
                Sm[np.ix_(l1y, l1y)] += (hy ** (2 * k + 1)) * ((J_Ey.T * wq) @ J_Ey)

    Dx = _trimmed_deriv_matrix_1d(x_min, x_max, n_el, p)
    Dy = _trimmed_deriv_matrix_1d(y_min, y_max, n_el, p)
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

    e1x = np.zeros(n1)
    e1x[: len(act_1x)] = 1.0
    green_err = float(np.max(np.abs((D0.T @ M - B_bnd) @ e1x)))

    A = np.zeros_like(K)
    A += K
    A -= N
    A -= N.T
    A += P
    A += gamma_c * Sc
    A = 0.5 * (A + A.T)

    Mass = np.zeros_like(M)
    Mass += M
    Mass += beta_M * Sm
    Mass = 0.5 * (Mass + Mass.T)

    B_ibp = D0.T @ Mass - B_bnd
    G0_m = D0.T @ Mass @ D0

    return dict(h=h, A=A, Mass=Mass, B_ibp=B_ibp, D0=D0, M0g=M0g, M_sing=M_sing, G0_m=G0_m, green_err=green_err)


def main():
    t0 = time.time()
    gp = UNIVERSAL_PARAMS
    print("==========================================================================")
    print("ROUND 2 ROUTE A' ARCHIVED 4-GEOMETRY VERIFICATION GATE (H1-ConsNK-Sing)")
    print(f"Universal parameters: {gp}")
    print("==========================================================================")

    # ------------------------------------------------------------------
    # GEOMETRY 1: UNFITTED CIRCULAR DISK R = 0.41 (p=1, 2, 3; n up to 48)
    # ------------------------------------------------------------------
    R_disk = 0.41
    exact_te_disk = sorted(
        [(jnp_zeros(1, 2)[0] / R_disk) ** 2] * 2
        + [(jnp_zeros(2, 2)[0] / R_disk) ** 2] * 2
        + [(jnp_zeros(0, 2)[0] / R_disk) ** 2] * 1
    )
    exact_tm_disk = sorted([(jn_zeros(0, 2)[0] / R_disk) ** 2] + [(jn_zeros(1, 2)[0] / R_disk) ** 2] * 2)

    print(f"\n[GEOMETRY 1] Unfitted Circular Disk R={R_disk} (S_sing = empty)")
    print(f"  Exact TE: {[round(x, 6) for x in exact_te_disk[:5]]} | Exact TM1: {exact_tm_disk[0]:.6f}")
    for p, ns in [(1, [12, 16, 24, 32, 48]), (2, [12, 16, 24, 32, 48]), (3, [10, 12, 16, 20, 24])]:
        print(f"\n  -- Disk p={p} --")
        pe1 = pe5 = peH = None
        pn = None
        for n in ns:
            d = assemble_circular_domain(n, p, R_disk, 0.0, gp["gamma_T"], gp["gamma_c"], gp["beta_M"])
            h = d["h"]
            C0 = gp["gamma_0"] * (h ** 0.5) * d["G0_m"] + (gp["gamma_p"] / h) * d["M0g"]
            ev, A_eff = solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=10)
            n_neg = int(np.sum(ev < -1e-6))
            pos = ev[ev > 1e-4]
            n_spur = int(np.sum(pos < 18.0))
            e1 = abs(pos[0] - exact_te_disk[0]) / exact_te_disk[0]
            e3 = abs(pos[2] - exact_te_disk[2]) / exact_te_disk[2]
            e5 = abs(pos[4] - exact_te_disk[4]) / exact_te_disk[4]

            evH_all = linalg.eigvalsh(d["AH"], d["Mass"], subset_by_index=[0, min(d["n1"] - 1, d["n0"] + 6)])
            n_zero_H = int(np.sum(np.abs(evH_all) < 1e-6))
            posH = evH_all[evH_all > 1e-4]
            eH = abs(posH[0] - exact_tm_disk[0]) / exact_tm_disk[0]

            grad_str = ""
            if n <= 32 and p in (1, 2):
                ev_g = solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                cond_c0 = float(np.linalg.cond(0.5 * (C0 + C0.T)))
                grad_str = f" | cond(C0)={cond_c0:.2e}, grad_min={ev_g[0]:.1f}"

            r1 = np.log(pe1 / e1) / np.log(n / pn) if pe1 else 0.0
            r5 = np.log(pe5 / e5) / np.log(n / pn) if pe5 else 0.0
            rH = np.log(peH / eH) / np.log(n / pn) if peH else 0.0
            print(
                f"  n={n:2d} (n1={d['n1']:4d}): green={d['green_err']:.1e}, neg={n_neg}, spur={n_spur}, "
                f"w1={pos[0]:.6f} (err={e1:.2e}, r={r1:.2f}), err3={e3:.2e}, err5={e5:.2e} (r={r5:.2f}) | "
                f"DualH zero={n_zero_H}/{d['n0']-1} TM1 err={eH:.2e} (r={rH:.2f}){grad_str}"
            )
            pe1, pe5, peH, pn = e1, e5, eH, n

    # ------------------------------------------------------------------
    # GEOMETRY 2: UNFITTED BAFFLED PEC CAVITY (r^{-1/2} TIP, n=8..32)
    # ------------------------------------------------------------------
    print("\n[GEOMETRY 2] Unfitted Baffled PEC Cavity [0,1]^2 \\ ([0, 0.55] x {0.523})")
    print("  Fitted n=160 ref: w1^2 = 3.6552 (extrap ~3.643), w2^2 = pi^2 = 9.8696, w3^2 = 16.1730")
    for p in (1, 2):
        print(f"\n  -- Baffled Cavity p={p} --")
        for n in (8, 12, 16, 24, 32):
            d = assemble_baffled_cavity(n, p, gamma_T=gp["gamma_T"], gamma_c=gp["gamma_c"], beta_M=gp["beta_M"])
            h = d["h"]
            C0 = (
                gp["gamma_0"] * (h ** 0.5) * d["G0_m"]
                + (gp["gamma_p"] / h) * d["M0g"]
                + (gp["gamma_s"] / h) * d["M_sing"]
            )
            ev, A_eff = solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
            n_neg = int(np.sum(ev < -1e-6))
            pos = ev[ev > 1e-4]
            n_spur = int(np.sum(pos < 2.0))
            evHz = linalg.eigvalsh(d["G0_vol"], d["M0_vol"], subset_by_index=[0, 6])
            posHz = evHz[evHz > 1e-4]
            grad_str = ""
            if n <= 24:
                ev_g = solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                grad_str = f" | grad_min={ev_g[0]:.1f}"
            print(
                f"  n={n:2d}: green={d['green_err']:.1e}, neg={n_neg}, spur<2={n_spur}, "
                f"H1-ConsNK-Sing={[round(float(x), 4) for x in pos[:5]]} | "
                f"Dual-Hz={[round(float(x), 4) for x in posHz[:3]]}{grad_str}"
            )

    # ------------------------------------------------------------------
    # GEOMETRY 3: UNFITTED SHIFTED L-SHAPED RESONATOR (r^{-1/3} CORNER)
    # ------------------------------------------------------------------
    exact_L = [1.475621824, 3.534031367, 9.869604401, 9.869604401, 11.389479398]
    print(f"\n[GEOMETRY 3] Unfitted Shifted L-Shaped PEC Resonator | Exact: {[round(x, 5) for x in exact_L]}")
    for box_name, box, ns in [
        ("shifted [-1.13,1.07]x[-1.11,1.09]", (-1.13, 1.07, -1.11, 1.09), [12, 18, 24, 32, 40, 48]),
        ("cell-center odd-n [-1,1]^2", (-1.0, 1.0, -1.0, 1.0), [11, 15, 19, 25, 31]),
    ]:
        for p in (1, 2):
            print(f"\n  -- L-Shape {box_name}, p={p} --")
            for n in ns:
                d = assemble_lshape_fast(n, p, box=box, gamma_T=gp["gamma_T"], gamma_c=gp["gamma_c"], beta_M=gp["beta_M"])
                h = d["h"]
                C0 = (
                    gp["gamma_0"] * (h ** 0.5) * d["G0_m"]
                    + (gp["gamma_p"] / h) * d["M0g"]
                    + (gp["gamma_s"] / h) * d["M_sing"]
                )
                ev, A_eff = solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
                n_neg = int(np.sum(ev < -1e-6))
                pos = ev[ev > 1e-4]
                n_spur = int(np.sum(pos < 1.0))
                e1 = abs(pos[0] - exact_L[0]) / exact_L[0]
                e2 = abs(pos[1] - exact_L[1]) / exact_L[1]
                grad_str = ""
                if n <= 20:
                    ev_g = solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=2)
                    grad_str = f" | grad_min={ev_g[0]:.1f}"
                print(
                    f"  n={n:2d}: green={d['green_err']:.1e}, neg={n_neg}, spur<1={n_spur}, "
                    f"lam[:4]={[round(float(x), 4) for x in pos[:4]]} | err1={e1:.2e}, err2={e2:.2e}{grad_str}"
                )

    # ------------------------------------------------------------------
    # GEOMETRY 4: UNFITTED COAXIAL PEC ANNULUS (b_0(Gamma)=2, TEM MODE)
    # ------------------------------------------------------------------
    R_in, R_out = 0.18, 0.42
    exact_te_coax, exact_tm_coax = exact_coax_modes(R_in, R_out)
    print(f"\n[GEOMETRY 4] Unfitted Coaxial PEC Annulus ({R_in} < r < {R_out}) (S_sing = empty)")
    print(f"  Exact TEM = 0.0, TE[:4] = {[round(x, 5) for x in exact_te_coax[:4]]}, TM1 = {exact_tm_coax[0]:.5f}")
    for p in (1, 2):
        print(f"\n  -- Coaxial Annulus p={p} --")
        p_tem = pe1 = None
        pn = None
        for n in (12, 16, 24, 32):
            d = assemble_circular_domain(n, p, R_out, R_in, gp["gamma_T"], gp["gamma_c"], gp["beta_M"])
            h = d["h"]
            C0 = gp["gamma_0"] * (h ** 0.5) * d["G0_m"] + (gp["gamma_p"] / h) * d["M0g"]
            ev, A_eff = solve_h1_consnk_lowest(d["A"], d["Mass"], d["B_ibp"], C0, n_eigs=8)
            n_neg = int(np.sum(ev < -1e-6))
            w_tem = float(ev[0])
            w_te1 = float(ev[1])
            w_te3 = float(ev[3])
            # Non-TEM spurious check: strictly between TEM (index 0) and TE1 (index 1) -> none if index 1 ~ TE1
            e1 = abs(w_te1 - exact_te_coax[0]) / exact_te_coax[0]
            r_tem = np.log(p_tem / w_tem) / np.log(n / pn) if p_tem else 0.0
            r1 = np.log(pe1 / e1) / np.log(n / pn) if pe1 else 0.0

            evH_all = linalg.eigvalsh(d["AH"], d["Mass"], subset_by_index=[0, min(d["n1"] - 1, d["n0"] + 6)])
            n_zero_H = int(np.sum(np.abs(evH_all) < 1e-6))
            posH = evH_all[evH_all > 1e-4]
            eH = abs(posH[0] - exact_tm_coax[0]) / exact_tm_coax[0]

            ev_g = solve_grad_block_lowest(A_eff, d["Mass"], d["D0"], n_eigs=3)
            print(
                f"  n={n:2d}: green={d['green_err']:.1e}, neg={n_neg}, "
                f"TEM={w_tem:.5f} (r={r_tem:.2f}), TE1={w_te1:.5f} (err={e1:.2e}, r={r1:.2f}), TE3={w_te3:.4f} | "
                f"grad=[TEM:{ev_g[0]:.4f}, g2:{ev_g[1]:.1f}, g3:{ev_g[2]:.1f}] | "
                f"DualH zeros={n_zero_H}/{d['n0']} (b1=1), TM1 err={eH:.2e}"
            )
            p_tem, pe1, pn = w_tem, e1, n

    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
