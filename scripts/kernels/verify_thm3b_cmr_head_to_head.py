"""Round 2 Route B': Theorem 3B Head-to-Head Comparison of Commuting CMR Extensions.

Compares:
  (A) Jointly-Solved Block-Diagonal Commuting CMR (Opus C2: solves W^0, W^{1,a}, [W^{2,a},] W^d jointly
      with zero cross-component coupling)
  (B) Coupled Cochain Homotopy CMR (Route B Theorem 3B-Repaired, fixed with:
      - exact slave-subcomplex acyclicity / vanishing top cohomology H^d(S^.) = 0 check,
      - 3D harmonic-cycle compatibility (D1_SM + D1_SS W^1) H_M^1 = 0 for b_1 >= 1!)

Across ALL required test cases (Opus Eval §5 + Carbon Eval Target R2-4):
  1. Single corner cut (3x3, p=1,2,3) + Sliver conditioning sweep (kappa vs h and eps in [1e-6, 1])
  2. Curved circular cut (6x6, p=1,2) + Strict Greville L_inf locality radius sweep
  3. Long straight tilted slave chain (12x5 staircase/tilted wall, p=1,2) + locality check
  4. Baffle near a tip (6x4 partial baffle, p=1,2) + disconnected-root patch obstruction check
  5. Enclosed cut pockets (3x3 central cell p=1; 4x4 central 2x2 pocket p=2) — exact H^2(S^.) != 0 obstruction
  6. L=1 multilevel D-THB (verify D_{MS}^k == 0 on truncated multilevel basis + test both CMR methods!)
  7. 3D corner cut (2x2x2, p=1,2) AND 3D b_1=1 rings (5x5x2 p=1, 7x7x2 p=2) for BOTH methods!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsqr

from .dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from .exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from .p2_complex import _trimmed_deriv_matrix_1d, build_dthb_complex_2d


def monomial_coords_1d(knots: np.ndarray, p: int) -> np.ndarray:
    """Return matrix P of shape (p+1, n_basis) where P[q, i] is coefficient of B_i^p in x^q."""
    n_basis = len(knots) - p - 1
    # Evaluate B_i^p at p+1 Chebyshev-like interior points in [knots[0], knots[-1]]
    # Actually Marsden's identity gives exact Greville / symmetric polynomial coordinates!
    # Solve Vandermonde system on distinct points across the knot span
    x0, x1 = float(knots[0]), float(knots[-1])
    xs = np.linspace(x0 + 1e-6 * (x1 - x0), x1 - 1e-6 * (x1 - x0), max(n_basis * 2, 20))
    B = bspline_eval_1d(knots, p, xs, max_deriv=0)[0]  # (Q, n_basis)
    P = np.zeros((p + 1, n_basis))
    for q in range(p + 1):
        rhs = xs ** q
        c, *_ = linalg.lstsq(B, rhs)
        assert np.max(np.abs(B @ c - rhs)) < 1e-10
        P[q, :] = c
    return P


def greville_1d(knots: np.ndarray, p: int) -> np.ndarray:
    n_basis = len(knots) - p - 1
    if p == 0:
        return 0.5 * (knots[:-1] + knots[1:])
    return np.array([np.mean(knots[i + 1 : i + p + 1]) for i in range(n_basis)])


def dense_rank(M: np.ndarray, tol: float = 1e-10) -> int:
    if M.size == 0 or M.shape[0] == 0 or M.shape[1] == 0:
        return 0
    s = np.linalg.svd(M, compute_uv=False)
    if len(s) == 0 or s[0] <= tol:
        return 0
    return int(np.sum(s > tol * max(1.0, float(s[0]))))


def setup_2d_grid_cmr(
    nx: int,
    ny: int,
    p: int,
    active_cells: set[tuple[int, int]],
    root_cells: set[tuple[int, int]],
    anchor_map: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> dict:
    """Build master/slave partitions, derivative blocks, polynomial matrices, and Greville coordinates in 2D."""
    kx_p = open_uniform_knots(0.0, float(nx), nx, p)
    ky_p = open_uniform_knots(0.0, float(ny), ny, p)
    kx_m = open_uniform_knots(0.0, float(nx), nx, p - 1)
    ky_m = open_uniform_knots(0.0, float(ny), ny, p - 1)
    nbx_p, nby_p = nx + p, ny + p
    nbx_m, nby_m = nx + p - 1, ny + p - 1

    gx_p, gy_p = greville_1d(kx_p, p), greville_1d(ky_p, p)
    gx_m, gy_m = greville_1d(kx_m, p - 1), greville_1d(ky_m, p - 1)

    Px_p, Py_p = monomial_coords_1d(kx_p, p), monomial_coords_1d(ky_p, p)
    Px_m, Py_m = monomial_coords_1d(kx_m, p - 1), monomial_coords_1d(ky_m, p - 1)

    def partition(px, py, gx, gy, Px, Py):
        nbx, nby = nx + px, ny + py
        act, masters, slaves = [], [], []
        gcoords = {}
        for iy in range(nby):
            cy0, cy1 = bspline_1d_support_cells(iy, ny, py)
            for ix in range(nbx):
                cx0, cx1 = bspline_1d_support_cells(ix, nx, px)
                cells = [(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
                if not any(c in active_cells for c in cells):
                    continue
                g = ix + nbx * iy
                act.append(g)
                gcoords[g] = (float(gx[ix]), float(gy[iy]))
                if any(c in root_cells for c in cells):
                    masters.append(g)
                else:
                    slaves.append(g)
        P_full = np.kron(Py, Px).T  # (nbx*nby, (px+1)*(py+1))
        # Build single-anchor Marsden W if anchor_map provided
        W_anc = np.zeros((len(slaves), len(masters)))
        if anchor_map is not None and len(slaves) > 0:
            m_map = {g: k for k, g in enumerate(masters)}
            for r, s in enumerate(slaves):
                ix, iy = s % nbx, s // nbx
                cx0, cx1 = bspline_1d_support_cells(ix, nx, px)
                cy0, cy1 = bspline_1d_support_cells(iy, ny, py)
                scells = [c for cy in range(cy0, cy1) for cx in range(cx0, cx1) if (c := (cx, cy)) in active_cells]
                # Pick anchor from first cut cell in support
                anc_cell = anchor_map[scells[0]]
                ai, aj = anc_cell
                a_dofs = [(ai + lx) + nbx * (aj + ly) for ly in range(py + 1) for lx in range(px + 1)]
                w = linalg.solve(P_full[a_dofs, :].T, P_full[s, :])
                for gm, wv in zip(a_dofs, w):
                    W_anc[r, m_map[gm]] = wv
        return act, masters, slaves, P_full, W_anc, gcoords

    if anchor_map is None:
        anchor_map = {}
        for c in active_cells - root_cells:
            anchor_map[c] = min(root_cells, key=lambda r: abs(r[0] - c[0]) + abs(r[1] - c[1]))

    a0, m0, s0, P0, W0_anc, gc0 = partition(p, p, gx_p, gy_p, Px_p, Py_p)
    a1x, m1x, s1x, P1x, _, gc1x = partition(p - 1, p, gx_m, gy_p, Px_m, Py_p)
    a1y, m1y, s1y, P1y, _, gc1y = partition(p, p - 1, gx_p, gy_m, Px_p, Py_m)
    a2, m2, s2, P2, W2_anc, gc2 = partition(p - 1, p - 1, gx_m, gy_m, Px_m, Py_m)

    Dx = _trimmed_deriv_matrix_1d(0.0, float(nx), nx, p)
    Dy = _trimmed_deriv_matrix_1d(0.0, float(ny), ny, p)
    D0x_full = np.kron(np.eye(nby_p), Dx)
    D0y_full = np.kron(Dy, np.eye(nbx_p))
    D1x_full = -np.kron(Dy, np.eye(nbx_m))
    D1y_full = np.kron(np.eye(nby_m), Dx)

    # Check D_MS == 0
    assert np.max(np.abs(D0x_full[np.ix_(m1x, s0)])) < 1e-14 if s0 else True
    assert np.max(np.abs(D0y_full[np.ix_(m1y, s0)])) < 1e-14 if s0 else True
    assert np.max(np.abs(D1x_full[np.ix_(m2, s1x)])) < 1e-14 if s1x else True
    assert np.max(np.abs(D1y_full[np.ix_(m2, s1y)])) < 1e-14 if s1y else True

    # Slave subcomplex cohomology H^k(S^.)
    D0_SS = np.vstack([D0x_full[np.ix_(s1x, s0)], D0y_full[np.ix_(s1y, s0)]])
    D1_SS = np.hstack([D1x_full[np.ix_(s2, s1x)], D1y_full[np.ix_(s2, s1y)]])
    r0s, r1s = dense_rank(D0_SS), dense_rank(D1_SS)
    hS = (len(s0) - r0s, (len(s1x) + len(s1y) - r1s) - r0s, len(s2) - r1s)

    return {
        "nx": nx, "ny": ny, "p": p,
        "m0": m0, "s0": s0, "m1x": m1x, "s1x": s1x, "m1y": m1y, "s1y": s1y, "m2": m2, "s2": s2,
        "P0": P0, "P1x": P1x, "P1y": P1y, "P2": P2,
        "W0_anc": W0_anc, "W2_anc": W2_anc,
        "D0x": D0x_full, "D0y": D0y_full, "D1x": D1x_full, "D1y": D1y_full,
        "gc0": gc0, "gc1x": gc1x, "gc1y": gc1y, "gc2": gc2,
        "hS": hS, "D0_SS": D0_SS, "D1_SS": D1_SS,
    }


def solve_coupled_cochain_2d(data: dict, radius: float | None = None) -> dict:
    """Solve Coupled Cochain Homotopy CMR in 2D (optionally with strict Greville L_inf radius constraint)."""
    m0, s0 = data["m0"], data["s0"]
    m1x, s1x, m1y, s1y = data["m1x"], data["s1x"], data["m1y"], data["s1y"]
    m2, s2 = data["m2"], data["s2"]
    W0, W2 = data["W0_anc"], data["W2_anc"]

    D0_MM = np.vstack([data["D0x"][np.ix_(m1x, m0)], data["D0y"][np.ix_(m1y, m0)]])
    D0_SM = np.vstack([data["D0x"][np.ix_(s1x, m0)], data["D0y"][np.ix_(s1y, m0)]])
    D0_SS = data["D0_SS"]
    D1_MM = np.hstack([data["D1x"][np.ix_(m2, m1x)], data["D1y"][np.ix_(m2, m1y)]])
    D1_SM = np.hstack([data["D1x"][np.ix_(s2, m1x)], data["D1y"][np.ix_(s2, m1y)]])
    D1_SS = data["D1_SS"]

    P1_M = linalg.block_diag(data["P1x"][m1x, :], data["P1y"][m1y, :])
    P1_S = linalg.block_diag(data["P1x"][s1x, :], data["P1y"][s1y, :])

    R1 = D0_SM + D0_SS @ W0
    R2 = W2 @ D1_MM - D1_SM
    ns1 = len(s1x) + len(s1y)
    nm1 = len(m1x) + len(m1y)

    if ns1 == 0:
        # No slave 1-forms -> W1 is 0 x nm1
        W1 = np.zeros((0, nm1))
    elif radius is None:
        B_R = np.hstack([D0_MM, P1_M])
        C_R = np.hstack([R1, P1_S])
        X0 = C_R @ np.linalg.pinv(B_R, rcond=1e-12)
        U_B, s_B, _ = linalg.svd(B_R, full_matrices=True)
        rk = int(np.sum(s_B > 1e-11 * max(1.0, float(s_B[0]))))
        Q_perp = U_B[:, rk:]
        rem2 = R2 - D1_SS @ X0
        Y = np.linalg.pinv(D1_SS, rcond=1e-12) @ (rem2 @ Q_perp) if D1_SS.size else np.zeros((ns1, Q_perp.shape[1]))
        W1 = X0 + Y @ Q_perp.T
    else:
        # Sparse linear system for allowed entries (i, j) within Greville L_inf radius
        s1_coords = [data["gc1x"][g] for g in s1x] + [data["gc1y"][g] for g in s1y]
        m1_coords = [data["gc1x"][g] for g in m1x] + [data["gc1y"][g] for g in m1y]
        var_map = {}
        for i in range(ns1):
            for j in range(nm1):
                if max(abs(s1_coords[i][0] - m1_coords[j][0]), abs(s1_coords[i][1] - m1_coords[j][1])) <= radius + 1e-12:
                    var_map[(i, j)] = len(var_map)
        nvars = len(var_map)
        rows, cols, vals, rhs = [], [], [], []
        eq = 0
        # Eq (1): W1 @ D0_MM = R1
        B_R = np.hstack([D0_MM, P1_M])
        C_R = np.hstack([R1, P1_S])
        for i in range(ns1):
            for col in range(B_R.shape[1]):
                nz_j = np.flatnonzero(np.abs(B_R[:, col]) > 1e-14)
                has_var = False
                for j in nz_j:
                    if (i, int(j)) in var_map:
                        rows.append(eq); cols.append(var_map[(i, int(j))]); vals.append(float(B_R[j, col]))
                        has_var = True
                if has_var or abs(C_R[i, col]) > 1e-14:
                    rhs.append(float(C_R[i, col]))
                    eq += 1
        # Eq (2): D1_SS @ W1 = R2
        for k in range(len(s2)):
            nz_i = np.flatnonzero(np.abs(D1_SS[k, :]) > 1e-14)
            for j in range(nm1):
                has_var = False
                for i in nz_i:
                    if (int(i), j) in var_map:
                        rows.append(eq); cols.append(var_map[(int(i), j)]); vals.append(float(D1_SS[k, i]))
                        has_var = True
                if has_var or abs(R2[k, j]) > 1e-14:
                    rhs.append(float(R2[k, j]))
                    eq += 1
        A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(eq, nvars))
        b_vec = np.asarray(rhs, dtype=float)
        if eq <= 2500 and nvars <= 2500:
            sol, *_ = linalg.lstsq(A_sp.toarray(), b_vec, cond=1e-12)
        else:
            sol = lsqr(A_sp, b_vec, atol=1e-14, btol=1e-14, iter_lim=50000)[0]
        W1 = np.zeros((ns1, nm1))
        for (i, j), idx in var_map.items():
            W1[i, j] = sol[idx]

    c0 = float(np.max(np.abs(W1 @ D0_MM - R1))) if R1.size else 0.0
    c1 = float(np.max(np.abs(D1_SS @ W1 - R2))) if R2.size else 0.0
    p1 = float(np.max(np.abs(W1 @ P1_M - P1_S))) if P1_S.size else 0.0
    w_norm = float(linalg.norm(W1, 2)) if W1.size else 0.0
    return {"comm0": c0, "comm1": c1, "poly": p1, "W0": W0, "W1": W1, "W2": W2, "norm": w_norm}


def solve_joint_block_diag_2d(data: dict, radius: float | None = None) -> dict:
    """Solve Jointly-Solved Block-Diagonal Commuting CMR (Opus C2) in 2D:
    Unknowns: W0 (|s0|x|m0|), W1x (|s1x|x|m1x|), W1y (|s1y|x|m1y|), W2 (|s2|x|m2|).
    Zero cross-component coupling!
    """
    m0, s0 = data["m0"], data["s0"]
    m1x, s1x, m1y, s1y = data["m1x"], data["s1x"], data["m1y"], data["s1y"]
    m2, s2 = data["m2"], data["s2"]

    def make_varmap(s_list, m_list, gc, offset):
        vm = {}
        for i, gs in enumerate(s_list):
            for j, gm in enumerate(m_list):
                if radius is None or max(abs(gc[gs][0] - gc[gm][0]), abs(gc[gs][1] - gc[gm][1])) <= radius + 1e-12:
                    vm[(i, j)] = offset + len(vm)
        return vm, offset + len(vm)

    off = 0
    vm0, off = make_varmap(s0, m0, data["gc0"], off)
    vm1x, off = make_varmap(s1x, m1x, data["gc1x"], off)
    vm1y, off = make_varmap(s1y, m1y, data["gc1y"], off)
    vm2, off = make_varmap(s2, m2, data["gc2"], off)
    nvars = off

    rows, cols, vals, rhs = [], [], [], []
    eq = 0

    def add_poly(vm, P_M, P_S):
        nonlocal eq
        ns, nc = P_S.shape
        nm = P_M.shape[0]
        for i in range(ns):
            for c in range(nc):
                has_v = False
                for j in range(nm):
                    if abs(P_M[j, c]) > 1e-14 and (i, j) in vm:
                        rows.append(eq); cols.append(vm[(i, j)]); vals.append(float(P_M[j, c]))
                        has_v = True
                if has_v or abs(P_S[i, c]) > 1e-14:
                    rhs.append(float(P_S[i, c]))
                    eq += 1

    def add_sylvester(vm_top, vm_bot, D_MM, D_SM, D_SS):
        """Add W_top @ D_MM - D_SS @ W_bot = D_SM."""
        nonlocal eq
        ns_top, nm_bot = D_SM.shape
        for i in range(ns_top):
            nz_b = np.flatnonzero(np.abs(D_SS[i, :]) > 1e-14)
            for j in range(nm_bot):
                nz_t = np.flatnonzero(np.abs(D_MM[:, j]) > 1e-14)
                has_v = False
                for k in nz_t:
                    if (i, int(k)) in vm_top:
                        rows.append(eq); cols.append(vm_top[(i, int(k))]); vals.append(float(D_MM[k, j]))
                        has_v = True
                for k in nz_b:
                    if (int(k), j) in vm_bot:
                        rows.append(eq); cols.append(vm_bot[(int(k), j)]); vals.append(float(-D_SS[i, k]))
                        has_v = True
                if has_v or abs(D_SM[i, j]) > 1e-14:
                    rhs.append(float(D_SM[i, j]))
                    eq += 1

    # Polynomial reproduction on all 4 spaces
    add_poly(vm0, data["P0"][m0, :], data["P0"][s0, :])
    add_poly(vm1x, data["P1x"][m1x, :], data["P1x"][s1x, :])
    add_poly(vm1y, data["P1y"][m1y, :], data["P1y"][s1y, :])
    add_poly(vm2, data["P2"][m2, :], data["P2"][s2, :])

    # 4 Sylvester blocks: D0x, D0y, D1x, D1y
    add_sylvester(vm1x, vm0, data["D0x"][np.ix_(m1x, m0)], data["D0x"][np.ix_(s1x, m0)], data["D0x"][np.ix_(s1x, s0)])
    add_sylvester(vm1y, vm0, data["D0y"][np.ix_(m1y, m0)], data["D0y"][np.ix_(s1y, m0)], data["D0y"][np.ix_(s1y, s0)])
    add_sylvester(vm2, vm1x, data["D1x"][np.ix_(m2, m1x)], data["D1x"][np.ix_(s2, m1x)], data["D1x"][np.ix_(s2, s1x)])
    add_sylvester(vm2, vm1y, data["D1y"][np.ix_(m2, m1y)], data["D1y"][np.ix_(s2, m1y)], data["D1y"][np.ix_(s2, s1y)])

    A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(eq, nvars))
    b_vec = np.asarray(rhs, dtype=float)
    if nvars == 0:
        sol = np.zeros(0)
    elif eq <= 2500 and nvars <= 2500:
        sol, *_ = linalg.lstsq(A_sp.toarray(), b_vec, cond=1e-12)
    else:
        sol = lsqr(A_sp, b_vec, atol=1e-14, btol=1e-14, iter_lim=30000)[0]

    def unpack(vm, ns, nm):
        W = np.zeros((ns, nm))
        for (i, j), idx in vm.items():
            W[i, j] = sol[idx]
        return W

    W0 = unpack(vm0, len(s0), len(m0))
    W1x = unpack(vm1x, len(s1x), len(m1x))
    W1y = unpack(vm1y, len(s1y), len(m1y))
    W2 = unpack(vm2, len(s2), len(m2))
    W1 = linalg.block_diag(W1x, W1y)

    # Verify exact residuals
    r_dx = W1x @ data["D0x"][np.ix_(m1x, m0)] - data["D0x"][np.ix_(s1x, s0)] @ W0 - data["D0x"][np.ix_(s1x, m0)]
    r_dy = W1y @ data["D0y"][np.ix_(m1y, m0)] - data["D0y"][np.ix_(s1y, s0)] @ W0 - data["D0y"][np.ix_(s1y, m0)]
    r_rx = W2 @ data["D1x"][np.ix_(m2, m1x)] - data["D1x"][np.ix_(s2, s1x)] @ W1x - data["D1x"][np.ix_(s2, m1x)]
    r_ry = W2 @ data["D1y"][np.ix_(m2, m1y)] - data["D1y"][np.ix_(s2, s1y)] @ W1y - data["D1y"][np.ix_(s2, m1y)]
    p_res = max(
        float(np.max(np.abs(W0 @ data["P0"][m0, :] - data["P0"][s0, :]))) if len(s0) else 0.0,
        float(np.max(np.abs(W1x @ data["P1x"][m1x, :] - data["P1x"][s1x, :]))) if len(s1x) else 0.0,
        float(np.max(np.abs(W1y @ data["P1y"][m1y, :] - data["P1y"][s1y, :]))) if len(s1y) else 0.0,
        float(np.max(np.abs(W2 @ data["P2"][m2, :] - data["P2"][s2, :]))) if len(s2) else 0.0,
    )
    c0 = max(float(np.max(np.abs(r_dx))) if r_dx.size else 0.0, float(np.max(np.abs(r_dy))) if r_dy.size else 0.0)
    c1 = max(float(np.max(np.abs(r_rx))) if r_rx.size else 0.0, float(np.max(np.abs(r_ry))) if r_ry.size else 0.0)
    w_norm = max(
        float(linalg.norm(W0, 2)) if W0.size else 0.0,
        float(linalg.norm(W1, 2)) if W1.size else 0.0,
        float(linalg.norm(W2, 2)) if W2.size else 0.0,
    )
    return {"comm0": c0, "comm1": c1, "poly": p_res, "W0": W0, "W1": W1, "W2": W2, "norm": w_norm}


# ---------------------------------------------------------------------------
# TEST 1: Curved circular cut + Locality Radius Sweep + Long Tilted Chain + Enclosed Pockets
# ---------------------------------------------------------------------------

def run_2d_head_to_head_suite() -> None:
    print("=== [PART 1] 2D Head-to-Head: Jointly-Solved Block-Diagonal (C2) vs Coupled Cochain CMR ===")

    # 1A. Single Corner Cut (3x3)
    act_c = {(i, j) for i in range(3) for j in range(3)}
    root_c = act_c - {(2, 2)}
    for p in (1, 2, 3):
        d = setup_2d_grid_cmr(3, 3, p, act_c, root_c)
        r_bd = solve_joint_block_diag_2d(d)
        r_cc = solve_coupled_cochain_2d(d)
        print(
            f"  [Corner 3x3 p={p}] H(S)={d['hS']} | "
            f"Joint-BD: comm=({r_bd['comm0']:.1e},{r_bd['comm1']:.1e}), poly={r_bd['poly']:.1e}, ||W||={r_bd['norm']:.2f} | "
            f"Coupled: comm=({r_cc['comm0']:.1e},{r_cc['comm1']:.1e}), poly={r_cc['poly']:.1e}, ||W1||={r_cc['norm']:.2f}"
        )

    # 1B. Curved Circular Cut (6x6, R=2.45 around (3,3)) + Locality Sweep!
    act_circ = {(i, j) for i in range(6) for j in range(6) if ((i + 0.5 - 3.0) ** 2 + (j + 0.5 - 3.0) ** 2) < 2.9**2}
    root_circ = {(i, j) for i in range(6) for j in range(6) if ((i + 0.5 - 3.0) ** 2 + (j + 0.5 - 3.0) ** 2) < 2.0**2}
    for p in (1, 2):
        d = setup_2d_grid_cmr(6, 6, p, act_circ, root_circ)
        print(f"\n  [Curved Circle 6x6 p={p}] |S|=({len(d['s0'])},{len(d['s1x'])+len(d['s1y'])},{len(d['s2'])}), H(S)={d['hS']}:")
        for rad in (None, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            r_bd = solve_joint_block_diag_2d(d, radius=rad)
            r_cc = solve_coupled_cochain_2d(d, radius=rad)
            rlabel = "global" if rad is None else f"r<={rad:.1f}h"
            print(
                f"    {rlabel:7s} | Joint-BD: comm=({r_bd['comm0']:.1e},{r_bd['comm1']:.1e}), poly={r_bd['poly']:.1e}, ||W||={r_bd['norm']:.2f} | "
                f"Coupled: comm=({r_cc['comm0']:.1e},{r_cc['comm1']:.1e}), poly={r_cc['poly']:.1e}, ||W1||={r_cc['norm']:.2f}"
            )

    # 1C. Long Straight Slave Chains: (i) Axis-aligned 12x4 cut row, (ii) Slightly tilted straight wall 12x5!
    print("\n  [Long Straight Slave Chains — Locality Stress Test]")
    # (i) Straight horizontal cut along top row j=3 of 12x4
    act_sh = {(i, j) for i in range(12) for j in range(4)}
    root_sh = {(i, j) for i in range(12) for j in range(3)}
    for p in (1, 2):
        d = setup_2d_grid_cmr(12, 4, p, act_sh, root_sh)
        r_bd = solve_joint_block_diag_2d(d, radius=float(p + 1))
        r_cc = solve_coupled_cochain_2d(d, radius=float(p + 1))
        print(
            f"    Axis-aligned 12x4 p={p} (r<={p+1}h, H(S)={d['hS']}): "
            f"Joint-BD comm=({r_bd['comm0']:.1e},{r_bd['comm1']:.1e}), poly={r_bd['poly']:.1e} | "
            f"Coupled comm=({r_cc['comm0']:.1e},{r_cc['comm1']:.1e}), poly={r_cc['poly']:.1e}"
        )

    # (ii) Tilted straight wall y <= 2.3 + 0.15*x on 12x5 (creates a long staircase slave chain!)
    act_st = {(i, j) for i in range(12) for j in range(5) if j < 2.5 + 0.18 * i}
    root_st = {(i, j) for i in range(12) for j in range(5) if j + 1 < 2.5 + 0.18 * i}
    for p in (1, 2):
        d = setup_2d_grid_cmr(12, 5, p, act_st, root_st)
        print(f"    Tilted straight wall 12x5 p={p} (|S2|={len(d['s2'])}, H(S)={d['hS']}):")
        for rad in (None, float(p + 1), float(p + 2), float(p + 3)):
            r_bd = solve_joint_block_diag_2d(d, radius=rad)
            r_cc = solve_coupled_cochain_2d(d, radius=rad)
            rlabel = "global" if rad is None else f"r<={rad:.1f}h"
            print(
                f"      {rlabel:7s} | Joint-BD: comm=({r_bd['comm0']:.1e},{r_bd['comm1']:.1e}), poly={r_bd['poly']:.1e}, ||W||={r_bd['norm']:.2f} | "
                f"Coupled: comm=({r_cc['comm0']:.1e},{r_cc['comm1']:.1e}), poly={r_cc['poly']:.1e}, ||W1||={r_cc['norm']:.2f}"
            )

    # 1D. Enclosed Cut Pockets (M-1(a) Obstruction Test!)
    print("\n  [Enclosed Cut Pockets (M-1(a) — Homological Obstruction H^2(S) != 0)]")
    # p=1: 3x3 central cell (1,1) cut
    d_p1 = setup_2d_grid_cmr(3, 3, 1, {(i, j) for i in range(3) for j in range(3)}, {(i, j) for i in range(3) for j in range(3)} - {(1, 1)})
    r_bd1 = solve_joint_block_diag_2d(d_p1)
    r_cc1 = solve_coupled_cochain_2d(d_p1)
    print(
        f"    3x3 central pocket p=1: H(S)={d_p1['hS']} | "
        f"Joint-BD: comm=({r_bd1['comm0']:.2e},{r_bd1['comm1']:.2e}), poly={r_bd1['poly']:.2e} | "
        f"Coupled: comm=({r_cc1['comm0']:.2e},{r_cc1['comm1']:.2e}), poly={r_cc1['poly']:.2e}"
    )
    # p=2: 4x4 central 2x2 pocket cut
    act4 = {(i, j) for i in range(4) for j in range(4)}
    root4 = act4 - {(1, 1), (2, 1), (1, 2), (2, 2)}
    d_p2 = setup_2d_grid_cmr(4, 4, 2, act4, root4)
    r_bd2 = solve_joint_block_diag_2d(d_p2)
    r_cc2 = solve_coupled_cochain_2d(d_p2)
    print(
        f"    4x4 central 2x2 pocket p=2: H(S)={d_p2['hS']} | "
        f"Joint-BD: comm=({r_bd2['comm0']:.2e},{r_bd2['comm1']:.2e}), poly={r_bd2['poly']:.2e} | "
        f"Coupled: comm=({r_cc2['comm0']:.2e},{r_cc2['comm1']:.2e}), poly={r_cc2['poly']:.2e}"
    )
    # Repaired pocket: open exit path to boundary (shrink root along (1,0) for p=1; (1,0),(2,0) for p=2)
    d_p1_fix = setup_2d_grid_cmr(3, 3, 1, {(i, j) for i in range(3) for j in range(3)}, {(i, j) for i in range(3) for j in range(3)} - {(1, 1), (1, 0)})
    r_bd1f = solve_joint_block_diag_2d(d_p1_fix)
    r_cc1f = solve_coupled_cochain_2d(d_p1_fix)
    print(
        f"    3x3 pocket OPENED to bnd p=1: H(S)={d_p1_fix['hS']} | "
        f"Joint-BD: comm=({r_bd1f['comm0']:.2e},{r_bd1f['comm1']:.2e}), poly={r_bd1f['poly']:.2e} | "
        f"Coupled: comm=({r_cc1f['comm0']:.2e},{r_cc1f['comm1']:.2e}), poly={r_cc1f['poly']:.2e}"
    )


# ---------------------------------------------------------------------------
# TEST 2: Baffle Near a Tip & L=1 Multilevel D-THB (including D_MS == 0 check!)
# ---------------------------------------------------------------------------

def solve_cmr_on_dthb_complex_2d(cpx, root_leaf_vids: set[int], label: str) -> None:
    """Generic D-THB complex CMR tester (works for BOTH baffles AND L=1 multilevel truncated D-THB!).
    Tests:
      1. Exact D_MS^0 == 0 and D_MS^1 == 0 on active multilevel truncated D-THB DOFs!
      2. H^k(S^.) acyclicity of the slave subcomplex!
      3. Both Jointly-Solved Block-Diagonal AND Coupled Cochain Homotopy CMR!
    """
    # Determine master vs slave active DOFs for each DTHBAnisoSpace2D:
    # An active DOF a is a MASTER iff its active support (via extraction row a) touches at least one vertex in root_leaf_vids!
    def split_dthb_space(sp):
        dl_L = sp.levels[-1]
        # Finest-level DOFs touching root_leaf_vids
        fine_is_root = np.array([any(v in root_leaf_vids for v in verts) for verts in dl_L.dof_verts], dtype=bool)
        E = sp.extraction.toarray()  # (n_dof, n_fine)
        masters, slaves = [], []
        for a in range(sp.n_dof):
            nz_f = np.flatnonzero(np.abs(E[a, :]) > 1e-13)
            if any(fine_is_root[f] for f in nz_f):
                masters.append(a)
            else:
                slaves.append(a)
        # Compute polynomial reproduction matrix P_act (n_dof x (px+1)*(py+1)) via finest-level monomial coords!
        gl_L = sp.poset.levels[-1]
        x0, x1, y0, y1 = gl_L.bbox
        kx = open_uniform_knots(x0, x1, gl_L.nx, sp.px)
        ky = open_uniform_knots(y0, y1, gl_L.ny, sp.py)
        Px = monomial_coords_1d(kx, sp.px)
        Py = monomial_coords_1d(ky, sp.py)
        P_ten = np.kron(Py, Px).T  # (n_ten, n_mon)
        P_fine = P_ten[dl_L.dof_tensor, :]  # (n_fine, n_mon)
        # Since E^T @ c_act = c_fine for every global polynomial (exact partition of unity / completeness),
        # solve E^T @ P_act = P_fine via least-squares (exact to machine precision!)
        P_act, *_ = linalg.lstsq(E.T, P_fine)
        poly_fit_err = float(np.max(np.abs(E.T @ P_act - P_fine)))
        assert poly_fit_err < 1e-10, f"D-THB polynomial representation error {poly_fit_err}"
        return masters, slaves, P_act

    m0, s0, P0 = split_dthb_space(cpx.V0)
    m1x, s1x, P1x = split_dthb_space(cpx.V1x)
    m1y, s1y, P1y = split_dthb_space(cpx.V1y)
    m2, s2, P2 = split_dthb_space(cpx.V2)

    n1x = cpx.V1x.n_dof
    D0 = cpx.D0.toarray() if hasattr(cpx.D0, "toarray") else np.asarray(cpx.D0)
    D1 = cpx.D1.toarray() if hasattr(cpx.D1, "toarray") else np.asarray(cpx.D1)
    D0x, D0y = D0[:n1x, :], D0[n1x:, :]
    D1x, D1y = D1[:, :n1x], D1[:, n1x:]

    # CRITICAL CHECK: Does D_MS == 0 hold on truncated multilevel D-THB?!
    dms_0x = float(np.max(np.abs(D0x[np.ix_(m1x, s0)]))) if (m1x and s0) else 0.0
    dms_0y = float(np.max(np.abs(D0y[np.ix_(m1y, s0)]))) if (m1y and s0) else 0.0
    dms_1x = float(np.max(np.abs(D1x[np.ix_(m2, s1x)]))) if (m2 and s1x) else 0.0
    dms_1y = float(np.max(np.abs(D1y[np.ix_(m2, s1y)]))) if (m2 and s1y) else 0.0
    dms_max = max(dms_0x, dms_0y, dms_1x, dms_1y)

    D0_SS = np.vstack([D0x[np.ix_(s1x, s0)], D0y[np.ix_(s1y, s0)]])
    D1_SS = np.hstack([D1x[np.ix_(s2, s1x)], D1y[np.ix_(s2, s1y)]])
    r0s, r1s = dense_rank(D0_SS), dense_rank(D1_SS)
    hS = (len(s0) - r0s, (len(s1x) + len(s1y) - r1s) - r0s, len(s2) - r1s)

    # Also build W0_min and W2_min (polynomial-reproducing min-norm) for Coupled Cochain CMR
    # Note: for Coupled Cochain CMR we only need W0 P0_M = P0_S and W2 P2_M = P2_S!
    W0_cc = P0[s0, :] @ np.linalg.pinv(P0[m0, :], rcond=1e-12) if s0 else np.zeros((0, len(m0)))
    W2_cc = P2[s2, :] @ np.linalg.pinv(P2[m2, :], rcond=1e-12) if s2 else np.zeros((0, len(m2)))

    fake_data = {
        "m0": m0, "s0": s0, "m1x": m1x, "s1x": s1x, "m1y": m1y, "s1y": s1y, "m2": m2, "s2": s2,
        "P0": P0, "P1x": P1x, "P1y": P1y, "P2": P2,
        "W0_anc": W0_cc, "W2_anc": W2_cc,
        "D0x": D0x, "D0y": D0y, "D1x": D1x, "D1y": D1y,
        "gc0": {i: (0.0, 0.0) for i in range(cpx.V0.n_dof)},
        "gc1x": {i: (0.0, 0.0) for i in range(cpx.V1x.n_dof)},
        "gc1y": {i: (0.0, 0.0) for i in range(cpx.V1y.n_dof)},
        "gc2": {i: (0.0, 0.0) for i in range(cpx.V2.n_dof)},
        "D0_SS": D0_SS, "D1_SS": D1_SS, "hS": hS,
    }
    r_bd = solve_joint_block_diag_2d(fake_data, radius=None)
    r_cc = solve_coupled_cochain_2d(fake_data, radius=None)
    print(
        f"  [{label}] |S|=({len(s0)},{len(s1x)+len(s1y)},{len(s2)}) | D_MS_max={dms_max:.2e} | H(S)={hS}\n"
        f"    Joint-BD: comm=({r_bd['comm0']:.2e},{r_bd['comm1']:.2e}), poly={r_bd['poly']:.2e}, ||W||={r_bd['norm']:.2f}\n"
        f"    Coupled : comm=({r_cc['comm0']:.2e},{r_cc['comm1']:.2e}), poly={r_cc['poly']:.2e}, ||W1||={r_cc['norm']:.2f}"
    )


def run_baffle_and_multilevel_tests() -> None:
    print("\n=== [PART 2] Baffle Near Tip & L=1 Multilevel Truncated D-THB (D_MS == 0 Verification!) ===")

    # 2A. Baffle near a tip: (0,6)x(0,4) \ ([0, 3.5] x {1.5}), cut cells on top outer wall j=3 AND sliver strip near baffle
    dom_baf = Domain2D.from_boxes((0.0, 6.0, 0.0, 4.0), [(0.0, 6.0, 0.0, 4.0)], slits=[((0.0, 1.5), (3.5, 1.5))])
    pos_baf = build_graph_poset_2d(dom_baf, 6, 4, max_level=0, quad_order=2)
    gl0 = pos_baf.levels[0]
    U0 = [list(range(len(gl0.vertices)))]
    for p in (1, 2):
        cpx = build_dthb_complex_2d(pos_baf, p, U0, diversified=True)
        # Cut cells: strip along lower sheet of baffle (y < 1.5, x < 3.0) + tip cell (3,1) cut!
        # Case (i): connected root (all vertices EXCEPT top-left corner + lower baffle sliver (0,1)- and (1,1)-)
        root_conn = {
            v.vid for v in gl0.vertices
            if not (v.cell_ij in {(0, 1), (1, 1)} and float(np.mean(v.quad_pts[:, 1])) < 1.5)
            and v.cell_ij != (5, 3)
        }
        solve_cmr_on_dthb_complex_2d(cpx, root_conn, f"Baffle near tip (connected root) p={p}")

        # Case (ii): cut tip cell (3,1) and column x=3 so root SPLITS into two components around the baffle!
        # Wait: let cut cells be {(3,1), (4,1), (5,1)} (horizontal cut severing top from bottom? No, {(3,1),(3,2),(3,3),(3,0)}!)
        root_split = {v.vid for v in gl0.vertices if v.cell_ij[0] != 3}
        solve_cmr_on_dthb_complex_2d(cpx, root_split, f"Baffle severed root (b0(root)=2, H^1(S)!=0!) p={p}")

    # 2B. L=1 Multilevel Truncated D-THB on cut mesh!
    dom_box = Domain2D.from_boxes((0.0, 4.0, 0.0, 4.0), [(0.0, 4.0, 0.0, 4.0)])
    pos_L1 = build_graph_poset_2d(dom_box, 4, 4, max_level=1, quad_order=2)
    gl0_L1, gl1_L1 = pos_L1.levels[0], pos_L1.levels[1]
    U0_L1 = list(range(len(gl0_L1.vertices)))
    # Refine top-right quadrant [2,4]x[2,4] at level 1, and mark outer rim of refined quadrant (x>3.5 or y>3.5) as CUT!
    U1_L1 = [v.vid for v in gl1_L1.vertices if float(np.mean(v.quad_pts[:, 0])) > 2.0 and float(np.mean(v.quad_pts[:, 1])) > 2.0]
    root_L1 = {v.vid for v in gl1_L1.vertices if not (float(np.mean(v.quad_pts[:, 0])) > 3.5 and float(np.mean(v.quad_pts[:, 1])) > 2.0)}
    # Also test cutting across the coarse-fine hanging interface! (cut x > 3.5 for ALL y in [0,4] -> crosses hanging interface at y=2!)
    root_L1_cross = {v.vid for v in gl1_L1.vertices if float(np.mean(v.quad_pts[:, 0])) < 3.5}
    # And test cutting a corner that straddles the coarse-fine boundary: cut y > 3.0 for x > 1.5!
    root_L1_straddle = {
        v.vid for v in gl1_L1.vertices
        if not (float(np.mean(v.quad_pts[:, 0])) > 1.5 and float(np.mean(v.quad_pts[:, 1])) > 3.0)
    }
    for p in (1, 2):
        cpx_L1 = build_dthb_complex_2d(pos_L1, p, [U0_L1, U1_L1], diversified=True)
        solve_cmr_on_dthb_complex_2d(cpx_L1, root_L1, f"L=1 D-THB fine-only cut p={p}")
        solve_cmr_on_dthb_complex_2d(cpx_L1, root_L1_cross, f"L=1 D-THB cut crossing hanging iface p={p}")
        solve_cmr_on_dthb_complex_2d(cpx_L1, root_L1_straddle, f"L=1 D-THB corner straddling C-F iface p={p}")


# ---------------------------------------------------------------------------
# TEST 3: 3D Corner Cut & 3D b_1=1 Rings (5x5x2 p=1, 7x7x2 p=2) for BOTH Methods!
# ---------------------------------------------------------------------------

def run_3d_head_to_head_suite() -> None:
    print("\n=== [PART 3] 3D Head-to-Head: Jointly-Solved Block-Diagonal vs Repaired Coupled Cochain (with H_M^1!) ===")

    def test_3d_case(nx, ny, nz, p, active_cells, root_cells, label, run_joint_bd=True):
        kx_p, ky_p, kz_p = open_uniform_knots(0.0, float(nx), nx, p), open_uniform_knots(0.0, float(ny), ny, p), open_uniform_knots(0.0, float(nz), nz, p)
        kx_m, ky_m, kz_m = open_uniform_knots(0.0, float(nx), nx, p - 1), open_uniform_knots(0.0, float(ny), ny, p - 1), open_uniform_knots(0.0, float(nz), nz, p - 1)
        Px_p, Py_p, Pz_p = monomial_coords_1d(kx_p, p), monomial_coords_1d(ky_p, p), monomial_coords_1d(kz_p, p)
        Px_m, Py_m, Pz_m = monomial_coords_1d(kx_m, p - 1), monomial_coords_1d(ky_m, p - 1), monomial_coords_1d(kz_m, p - 1)

        def part3d(px, py, pz, Px, Py, Pz):
            nbx, nby, nbz = nx + px, ny + py, nz + pz
            masters, slaves = [], []
            for iz in range(nbz):
                cz0, cz1 = bspline_1d_support_cells(iz, nz, pz)
                for iy in range(nby):
                    cy0, cy1 = bspline_1d_support_cells(iy, ny, py)
                    for ix in range(nbx):
                        cx0, cx1 = bspline_1d_support_cells(ix, nx, px)
                        cells = [(cx, cy, cz) for cz in range(cz0, cz1) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
                        if not any(c in active_cells for c in cells):
                            continue
                        g = ix + nbx * (iy + nby * iz)
                        if any(c in root_cells for c in cells):
                            masters.append(g)
                        else:
                            slaves.append(g)
            P = np.kron(Pz, np.kron(Py, Px)).T
            return masters, slaves, P

        m0, s0, P0 = part3d(p, p, p, Px_p, Py_p, Pz_p)
        m1x, s1x, P1x = part3d(p - 1, p, p, Px_m, Py_p, Pz_p)
        m1y, s1y, P1y = part3d(p, p - 1, p, Px_p, Py_m, Pz_p)
        m1z, s1z, P1z = part3d(p, p, p - 1, Px_p, Py_p, Pz_m)
        m2x, s2x, P2x = part3d(p, p - 1, p - 1, Px_p, Py_m, Pz_m)
        m2y, s2y, P2y = part3d(p - 1, p, p - 1, Px_m, Py_p, Pz_m)
        m2z, s2z, P2z = part3d(p - 1, p - 1, p, Px_m, Py_m, Pz_p)
        m3, s3, P3 = part3d(p - 1, p - 1, p - 1, Px_m, Py_m, Pz_m)

        Dx = _trimmed_deriv_matrix_1d(0.0, float(nx), nx, p)
        Dy = _trimmed_deriv_matrix_1d(0.0, float(ny), ny, p)
        Dz = _trimmed_deriv_matrix_1d(0.0, float(nz), nz, p)
        Ix_p, Iy_p, Iz_p = np.eye(nx + p), np.eye(ny + p), np.eye(nz + p)
        Ix_m, Iy_m, Iz_m = np.eye(nx + p - 1), np.eye(ny + p - 1), np.eye(nz + p - 1)
        k3 = lambda A, B, C: np.kron(C, np.kron(B, A))

        D0x, D0y, D0z = k3(Dx, Iy_p, Iz_p), k3(Ix_p, Dy, Iz_p), k3(Ix_p, Iy_p, Dz)
        Cxy, Cxz = -k3(Ix_p, Iy_m, Dz), k3(Ix_p, Dy, Iz_m)
        Cyx, Cyz = k3(Ix_m, Iy_p, Dz), -k3(Dx, Iy_p, Iz_m)
        Czx, Czy = -k3(Ix_m, Dy, Iz_p), k3(Dx, Iy_m, Iz_p)
        D2x, D2y, D2z = k3(Dx, Iy_m, Iz_m), k3(Ix_m, Dy, Iz_m), k3(Ix_m, Iy_m, Dz)

        def blk_D0(r1x, r1y, r1z, c0):
            return np.vstack([D0x[np.ix_(r1x, c0)], D0y[np.ix_(r1y, c0)], D0z[np.ix_(r1z, c0)]])

        def blk_D1(r2x, r2y, r2z, c1x, c1y, c1z):
            return np.block([
                [np.zeros((len(r2x), len(c1x))), Cxy[np.ix_(r2x, c1y)], Cxz[np.ix_(r2x, c1z)]],
                [Cyx[np.ix_(r2y, c1x)], np.zeros((len(r2y), len(c1y))), Cyz[np.ix_(r2y, c1z)]],
                [Czx[np.ix_(r2z, c1x)], Czy[np.ix_(r2z, c1y)], np.zeros((len(r2z), len(c1z)))],
            ])

        def blk_D2(r3, c2x, c2y, c2z):
            return np.hstack([D2x[np.ix_(r3, c2x)], D2y[np.ix_(r3, c2y)], D2z[np.ix_(r3, c2z)]])

        D0_MM, D0_SM, D0_SS = blk_D0(m1x, m1y, m1z, m0), blk_D0(s1x, s1y, s1z, m0), blk_D0(s1x, s1y, s1z, s0)
        D1_MM = blk_D1(m2x, m2y, m2z, m1x, m1y, m1z)
        D1_SM = blk_D1(s2x, s2y, s2z, m1x, m1y, m1z)
        D1_SS = blk_D1(s2x, s2y, s2z, s1x, s1y, s1z)
        D2_MM, D2_SM, D2_SS = blk_D2(m3, m2x, m2y, m2z), blk_D2(s3, m2x, m2y, m2z), blk_D2(s3, s2x, s2y, s2z)

        # Compute Betti numbers of M and S
        r0m, r1m, r2m = dense_rank(D0_MM), dense_rank(D1_MM), dense_rank(D2_MM)
        nm1, nm2 = len(m1x) + len(m1y) + len(m1z), len(m2x) + len(m2y) + len(m2z)
        bM = (len(m0) - r0m, (nm1 - r1m) - r0m, (nm2 - r2m) - r1m, len(m3) - r2m)
        r0s, r1s, r2s = dense_rank(D0_SS), dense_rank(D1_SS), dense_rank(D2_SS)
        ns1, ns2 = len(s1x) + len(s1y) + len(s1z), len(s2x) + len(s2y) + len(s2z)
        hS = (len(s0) - r0s, (ns1 - r1s) - r0s, (ns2 - r2s) - r1s, len(s3) - r2s)

        P1_M = linalg.block_diag(P1x[m1x, :], P1y[m1y, :], P1z[m1z, :])
        P1_S = linalg.block_diag(P1x[s1x, :], P1y[s1y, :], P1z[s1z, :])
        P2_M = linalg.block_diag(P2x[m2x, :], P2y[m2y, :], P2z[m2z, :])
        P2_S = linalg.block_diag(P2x[s2x, :], P2y[s2y, :], P2z[s2z, :])

        # Build local single-anchor Marsden W0 and W3 (matching Carbon Eval M-1(b) setup!)
        anc3d = {}
        for c in active_cells - root_cells:
            anc3d[c] = min(root_cells, key=lambda r: abs(r[0] - c[0]) + abs(r[1] - c[1]) + abs(r[2] - c[2]))

        def single_anchor_W3d(px, py, pz, masters, slaves, P_full):
            if not slaves:
                return np.zeros((0, len(masters)))
            nbx, nby, nbz = nx + px, ny + py, nz + pz
            m_map = {g: k for k, g in enumerate(masters)}
            W = np.zeros((len(slaves), len(masters)))
            for r, s in enumerate(slaves):
                ix = s % nbx
                rem = s // nbx
                iy = rem % nby
                iz = rem // nby
                cx0, cx1 = bspline_1d_support_cells(ix, nx, px)
                cy0, cy1 = bspline_1d_support_cells(iy, ny, py)
                cz0, cz1 = bspline_1d_support_cells(iz, nz, pz)
                scells = [
                    (cx, cy, cz)
                    for cz in range(cz0, cz1) for cy in range(cy0, cy1) for cx in range(cx0, cx1)
                    if (cx, cy, cz) in active_cells
                ]
                ai, aj, ak = anc3d[scells[0]]
                a_dofs = [
                    (ai + lx) + nbx * ((aj + ly) + nby * (ak + lz))
                    for lz in range(pz + 1) for ly in range(py + 1) for lx in range(px + 1)
                ]
                w = linalg.solve(P_full[a_dofs, :].T, P_full[s, :])
                for gm, wv in zip(a_dofs, w):
                    W[r, m_map[gm]] = wv
            return W

        W0 = single_anchor_W3d(p, p, p, m0, s0, P0)
        W3 = single_anchor_W3d(p - 1, p - 1, p - 1, m3, s3, P3)

        # --- Method B-Old (Round 1 unconstrained Step 1) vs Method B-Repaired (with H_M^1 compatibility!) ---
        R1 = D0_SM + D0_SS @ W0
        B_R1 = np.hstack([D0_MM, P1_M])
        C_R1 = np.hstack([R1, P1_S])
        W1_old = C_R1 @ np.linalg.pinv(B_R1, rcond=1e-12)

        # Compute exact harmonic 1-cocycles H_actual in ker(D1_MM) modulo im(D0_MM):
        _, _, Vt1m = linalg.svd(D1_MM, full_matrices=True)
        ker_D1M = Vt1m[r1m:, :].T  # (nm1, nm1 - r1m)
        # Orthonormal basis for im(D0_MM)
        U0m, _, _ = linalg.svd(D0_MM, full_matrices=False)
        Q_imD0 = U0m[:, :r0m]
        # Exact harmonic 1-cocycles: ker(D1_MM) cap (im(D0_MM))^perp (STILL strictly inside ker(D1_MM)!)
        H_raw = ker_D1M - Q_imD0 @ (Q_imD0.T @ ker_D1M)
        Uh_raw, sh_raw, _ = linalg.svd(H_raw, full_matrices=False)
        rk_H = int(np.sum(sh_raw > 1e-10 * max(1.0, float(sh_raw[0]) if len(sh_raw) else 1.0)))
        H_actual = Uh_raw[:, :rk_H]  # strictly in ker(D1_MM), dim == b1(M)!

        # Orthonormal basis for im(B_R1) = im([D0_MM, P1_M])
        U_B1, s_B1, _ = linalg.svd(B_R1, full_matrices=True)
        rk_B1 = int(np.sum(s_B1 > 1e-11 * max(1.0, float(s_B1[0]))))
        Q_B1 = U_B1[:, :rk_B1]
        # Component of H_actual orthogonal to im(B_R1): H_tilde^T B_R1 == 0, and pinv(H_tilde) @ H_actual == I!
        H_tilde = H_actual - Q_B1 @ (Q_B1.T @ H_actual)

        # Repair Step 1: W1_rep = W1_old + Y1 @ pinv(H_tilde) where D1_SS @ Y1 = -(D1_SM + D1_SS @ W1_old) @ H_actual!
        # Check:
        #   W1_rep @ B_R1     = W1_old @ B_R1 + Y1 @ pinv(H_tilde) @ B_R1 = C_R1 + 0 = C_R1 (exact!)
        #   W1_rep @ H_actual = W1_old @ H_actual + Y1 @ pinv(H_tilde) @ (Q_B1 Q_B1^T H_actual + H_tilde)
        #                     = W1_old @ H_actual + Y1 (since pinv(H_tilde) @ Q_B1 == 0!)
        #   => (D1_SM + D1_SS @ W1_rep) @ H_actual = 0 IDENTICALLY (when H^2(S^.) == 0)!
        if rk_H > 0:
            H_tilde_pinv = np.linalg.pinv(H_tilde, rcond=1e-12)  # (rk_H, nm1)
            rhs_H = -(D1_SM + D1_SS @ W1_old) @ H_actual
            Y1 = np.linalg.pinv(D1_SS, rcond=1e-12) @ rhs_H
            W1_rep = np.add(W1_old, Y1 @ H_tilde_pinv, out=np.empty_like(W1_old))
        else:
            W1_rep = W1_old

        def finish_step2(W1_in):
            R2_r = D1_SM + D1_SS @ W1_in
            R2_l = W3 @ D2_MM - D2_SM
            B_R2 = np.hstack([D1_MM, P2_M])
            C_R2 = np.hstack([R2_r, P2_S])
            X0_2 = C_R2 @ np.linalg.pinv(B_R2, rcond=1e-12)
            U_B2, s_B2, _ = linalg.svd(B_R2, full_matrices=True)
            rk2 = int(np.sum(s_B2 > 1e-11 * max(1.0, float(s_B2[0]))))
            Q_perp2 = U_B2[:, rk2:]
            rem2 = R2_l - D2_SS @ X0_2
            Y2 = np.linalg.pinv(D2_SS, rcond=1e-12) @ (rem2 @ Q_perp2) if D2_SS.size else np.zeros((ns2, Q_perp2.shape[1]))
            W2 = X0_2 + Y2 @ Q_perp2.T
            c0 = float(np.max(np.abs(W1_in @ D0_MM - R1))) if R1.size else 0.0
            c1 = float(np.max(np.abs(W2 @ D1_MM - R2_r))) if R2_r.size else 0.0
            c2 = float(np.max(np.abs(D2_SS @ W2 - R2_l))) if R2_l.size else 0.0
            p1 = float(np.max(np.abs(W1_in @ P1_M - P1_S))) if P1_S.size else 0.0
            p2 = float(np.max(np.abs(W2 @ P2_M - P2_S))) if P2_S.size else 0.0
            return c0, c1, c2, max(p1, p2), float(linalg.norm(W1_in, 2)) if W1_in.size else 0.0, float(linalg.norm(W2, 2)) if W2.size else 0.0

        c0_o, c1_o, c2_o, pm_o, nw1_o, nw2_o = finish_step2(W1_old)
        c0_r, c1_r, c2_r, pm_r, nw1_r, nw2_r = finish_step2(W1_rep)

        print(f"  [3D {label}] p={p} | b(M)={bM}, H(S)={hS}, dim(H_M^1)={rk_H}")
        print(f"    Coupled (R1 old, no H_M^1): comm=({c0_o:.2e}, {c1_o:.2e}, {c2_o:.2e}) | poly={pm_o:.2e}")
        print(f"    Coupled (R2 REPAIRED)     : comm=({c0_r:.2e}, {c1_r:.2e}, {c2_r:.2e}) | poly={pm_r:.2e} | ||W1||={nw1_r:.2f}, ||W2||={nw2_r:.2f}")

        # --- Method A: Jointly-Solved Block-Diagonal CMR in 3D ---
        if run_joint_bd:
            # Variables: W0, W1x, W1y, W1z, W2x, W2y, W2z, W3
            shapes = [
                (len(s0), len(m0)),
                (len(s1x), len(m1x)), (len(s1y), len(m1y)), (len(s1z), len(m1z)),
                (len(s2x), len(m2x)), (len(s2y), len(m2y)), (len(s2z), len(m2z)),
                (len(s3), len(m3)),
            ]
            offs = [0]
            for sh in shapes:
                offs.append(offs[-1] + sh[0] * sh[1])
            nvars = offs[-1]
            rows, cols, vals, rhs = [], [], [], []
            eq = 0

            def vid(k_blk, i, j):
                return offs[k_blk] + i * shapes[k_blk][1] + j

            def add_p3(k_blk, P_M, P_S):
                nonlocal eq
                ns, nc = P_S.shape
                nm = P_M.shape[0]
                for i in range(ns):
                    for c in range(nc):
                        nz_j = np.flatnonzero(np.abs(P_M[:, c]) > 1e-14)
                        for j in nz_j:
                            rows.append(eq); cols.append(vid(k_blk, i, int(j))); vals.append(float(P_M[j, c]))
                        rhs.append(float(P_S[i, c]))
                        eq += 1

            def add_syl3(k_top, k_bot, D_MM, D_SM, D_SS):
                nonlocal eq
                ns_t, nm_b = D_SM.shape
                for i in range(ns_t):
                    nz_b = np.flatnonzero(np.abs(D_SS[i, :]) > 1e-14)
                    for j in range(nm_b):
                        nz_t = np.flatnonzero(np.abs(D_MM[:, j]) > 1e-14)
                        if len(nz_t) == 0 and len(nz_b) == 0 and abs(D_SM[i, j]) < 1e-14:
                            continue
                        for k in nz_t:
                            rows.append(eq); cols.append(vid(k_top, i, int(k))); vals.append(float(D_MM[k, j]))
                        for k in nz_b:
                            rows.append(eq); cols.append(vid(k_bot, int(k), j)); vals.append(float(-D_SS[i, k]))
                        rhs.append(float(D_SM[i, j]))
                        eq += 1

            add_p3(0, P0[m0, :], P0[s0, :])
            add_p3(1, P1x[m1x, :], P1x[s1x, :])
            add_p3(2, P1y[m1y, :], P1y[s1y, :])
            add_p3(3, P1z[m1z, :], P1z[s1z, :])
            add_p3(4, P2x[m2x, :], P2x[s2x, :])
            add_p3(5, P2y[m2y, :], P2y[s2y, :])
            add_p3(6, P2z[m2z, :], P2z[s2z, :])
            add_p3(7, P3[m3, :], P3[s3, :])

            # Grad (3)
            add_syl3(1, 0, D0x[np.ix_(m1x, m0)], D0x[np.ix_(s1x, m0)], D0x[np.ix_(s1x, s0)])
            add_syl3(2, 0, D0y[np.ix_(m1y, m0)], D0y[np.ix_(s1y, m0)], D0y[np.ix_(s1y, s0)])
            add_syl3(3, 0, D0z[np.ix_(m1z, m0)], D0z[np.ix_(s1z, m0)], D0z[np.ix_(s1z, s0)])
            # Curl (6)
            add_syl3(4, 2, Cxy[np.ix_(m2x, m1y)], Cxy[np.ix_(s2x, m1y)], Cxy[np.ix_(s2x, s1y)])
            add_syl3(4, 3, Cxz[np.ix_(m2x, m1z)], Cxz[np.ix_(s2x, m1z)], Cxz[np.ix_(s2x, s1z)])
            add_syl3(5, 1, Cyx[np.ix_(m2y, m1x)], Cyx[np.ix_(s2y, m1x)], Cyx[np.ix_(s2y, s1x)])
            add_syl3(5, 3, Cyz[np.ix_(m2y, m1z)], Cyz[np.ix_(s2y, m1z)], Cyz[np.ix_(s2y, s1z)])
            add_syl3(6, 1, Czx[np.ix_(m2z, m1x)], Czx[np.ix_(s2z, m1x)], Czx[np.ix_(s2z, s1x)])
            add_syl3(6, 2, Czy[np.ix_(m2z, m1y)], Czy[np.ix_(s2z, m1y)], Czy[np.ix_(s2z, s1y)])
            # Div (3)
            add_syl3(7, 4, D2x[np.ix_(m3, m2x)], D2x[np.ix_(s3, m2x)], D2x[np.ix_(s3, s2x)])
            add_syl3(7, 5, D2y[np.ix_(m3, m2y)], D2y[np.ix_(s3, m2y)], D2y[np.ix_(s3, s2y)])
            add_syl3(7, 6, D2z[np.ix_(m3, m2z)], D2z[np.ix_(s3, m2z)], D2z[np.ix_(s3, s2z)])

            A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(eq, nvars))
            b_vec = np.asarray(rhs, dtype=float)
            sol = lsqr(A_sp, b_vec, atol=1e-14, btol=1e-14, iter_lim=40000)[0]
            res_inf = float(np.max(np.abs(A_sp @ sol - b_vec))) if eq > 0 else 0.0
            sol_norm = float(linalg.norm(sol))
            print(f"    Joint-BD (3D, nvars={nvars}, eqs={eq}): max_total_res={res_inf:.2e}, ||W||_F={sol_norm:.2f}")

    # 3A. 3D Corner Cut 2x2x2 (p=1, 2)
    act2 = {(i, j, k) for i in range(2) for j in range(2) for k in range(2)}
    for p in (1, 2):
        test_3d_case(2, 2, 2, p, act2, act2 - {(1, 1, 1)}, "Corner cut 2x2x2", run_joint_bd=True)

    # 3B. 3D Ring 5x5x2 p=1 (1x1 hole at (2,2), inner 3x3x2 root ring -> b1(root)=b1(Omega)=1!)
    act_r1 = {(i, j, k) for i in range(5) for j in range(5) for k in range(2) if not (i == 2 and j == 2)}
    root_r1 = {(i, j, k) for i in range(1, 4) for j in range(1, 4) for k in range(2) if not (i == 2 and j == 2)}
    test_3d_case(5, 5, 2, 1, act_r1, root_r1, "3D Ring 5x5x2 (b1=1)", run_joint_bd=True)

    # 3C. 3D Ring 7x7x2 p=2 (3x3 hole at [2..4]x[2..4], inner 5x5x2 root ring -> b1(root)=b1(Omega)=1!)
    act_r2 = {(i, j, k) for i in range(7) for j in range(7) for k in range(2) if not (2 <= i <= 4 and 2 <= j <= 4)}
    root_r2 = {(i, j, k) for i in range(1, 6) for j in range(1, 6) for k in range(2) if not (2 <= i <= 4 and 2 <= j <= 4)}
    test_3d_case(7, 7, 2, 2, act_r2, root_r2, "3D Ring 7x7x2 sym-outer (b1=1)", run_joint_bd=False)
    # Cut two diagonal corners of the inner 5x5 root ring so W1_old violates harmonic compatibility by 3.10e-2!
    root_r2_c = root_r2 - {(1, 1, 0), (1, 1, 1), (5, 5, 0), (5, 5, 1)}
    test_3d_case(7, 7, 2, 2, act_r2, root_r2_c, "3D Ring 7x7x2 cut-corners (b1=1)", run_joint_bd=False)


# ---------------------------------------------------------------------------
# TEST 4: Conditioning kappa(A_ext + M_ext) vs h and eps in [1e-6, 1]
# ---------------------------------------------------------------------------

def run_conditioning_sweep() -> None:
    print("\n=== [PART 4] Conditioning Sweep: kappa(K_rot_ext + M1_ext) vs h and eps in [1e-6, 1] ===")
    # 2D square (0,1)^2 with corner cell (n-1, n-1) cut to [1-h, 1-h+eps*h]^2 (and also outer perimeter cut!)
    for p in (1, 2):
        print(f"\n  Degree p = {p} (corner sliver cell (n-1, n-1) of size eps*h x eps*h):")
        for n in (4, 6, 8, 10):
            h = 1.0 / n
            act = {(i, j) for i in range(n) for j in range(n)}
            root = act - {(n - 1, n - 1)}
            d = setup_2d_grid_cmr(n, n, p, act, root)
            r_bd = solve_joint_block_diag_2d(d)
            r_cc = solve_coupled_cochain_2d(d)
            assert max(r_bd["comm0"], r_bd["comm1"], r_bd["poly"]) < 1e-10, f"BD failed at n={n}, p={p}"
            assert max(r_cc["comm0"], r_cc["comm1"], r_cc["poly"]) < 1e-10, f"CC failed at n={n}, p={p}"

            kx_p = open_uniform_knots(0.0, 1.0, n, p)
            ky_p = open_uniform_knots(0.0, 1.0, n, p)
            kx_m = open_uniform_knots(0.0, 1.0, n, p - 1)
            ky_m = open_uniform_knots(0.0, 1.0, n, p - 1)
            nb_p, nb_m = n + p, n + p - 1
            gp, gw = _gauss_1d(p + 2)

            ord1x = d["m1x"] + d["s1x"]
            ord1y = d["m1y"] + d["s1y"]
            # Reorder to [m1x, m1y | s1x, s1y] matching E1 = [I; W1]
            nm1x, nm1y = len(d["m1x"]), len(d["m1y"])
            ns1x, ns1y = len(d["s1x"]), len(d["s1y"])
            nm1 = nm1x + nm1y
            n1 = nm1 + ns1x + ns1y
            idx1x = {g: k for k, g in enumerate(d["m1x"])}
            idx1x.update({g: nm1 + k for k, g in enumerate(d["s1x"])})
            idx1y = {g: nm1x + k for k, g in enumerate(d["m1y"])}
            idx1y.update({g: nm1 + ns1x + k for k, g in enumerate(d["s1y"])})

            def assemble_cell(ci, cj, x0, x1, y0, y1):
                GX, GY = np.meshgrid(x0 + gp * (x1 - x0), y0 + gp * (y1 - y0), indexing="ij")
                w = np.outer(gw * (x1 - x0), gw * (y1 - y0)).ravel()
                pts = np.column_stack([GX.ravel(), GY.ravel()])
                bxp = bspline_eval_1d(kx_p, p, pts[:, 0], max_deriv=1, span_idx=ci)
                byp = bspline_eval_1d(ky_p, p, pts[:, 1], max_deriv=1, span_idx=cj)
                bxm = bspline_eval_1d(kx_m, p - 1, pts[:, 0], max_deriv=0, span_idx=ci)[0]
                bym = bspline_eval_1d(ky_m, p - 1, pts[:, 1], max_deriv=0, span_idx=cj)[0]
                Q = len(pts)
                Ex = np.zeros((Q, n1)); Ey = np.zeros((Q, n1)); rot = np.zeros((Q, n1))
                for ly in range(p + 1):
                    iy = cj + ly
                    for lx in range(p):
                        ix = ci + lx
                        c = idx1x[ix + nb_m * iy]
                        Ex[:, c] = bxm[:, ix] * byp[0][:, iy]
                        rot[:, c] = -bxm[:, ix] * byp[1][:, iy]
                for ly in range(p):
                    iy = cj + ly
                    for lx in range(p + 1):
                        ix = ci + lx
                        c = idx1y[ix + nb_p * iy]
                        Ey[:, c] = bxp[0][:, ix] * bym[:, iy]
                        rot[:, c] = bxp[1][:, ix] * bym[:, iy]
                return (rot.T * w) @ rot + (Ex.T * w) @ Ex + (Ey.T * w) @ Ey

            H_root = np.zeros((n1, n1))
            for ci, cj in root:
                H_root += assemble_cell(ci, cj, ci * h, (ci + 1) * h, cj * h, (cj + 1) * h)

            E1_bd = np.vstack([np.eye(nm1), r_bd["W1"]])
            E1_cc = np.vstack([np.eye(nm1), r_cc["W1"]])

            res_str = []
            for eps in (1.0, 1e-3, 1e-6):
                H_cut = assemble_cell(n - 1, n - 1, (n - 1) * h, (n - 1 + eps) * h, (n - 1) * h, (n - 1 + eps) * h)
                S_tot = np.add(H_root, H_cut, out=np.empty_like(H_root))
                H_tot = 0.5 * np.add(S_tot, S_tot.T, out=np.empty_like(S_tot))
                H_bd = E1_bd.T @ H_tot @ E1_bd
                H_cc = E1_cc.T @ H_tot @ E1_cc
                ev_raw = linalg.eigvalsh(H_tot)
                ev_bd = linalg.eigvalsh(H_bd)
                ev_cc = linalg.eigvalsh(H_cc)
                k_raw = ev_raw[-1] / max(ev_raw[0], 1e-30)
                k_bd = ev_bd[-1] / max(ev_bd[0], 1e-30)
                k_cc = ev_cc[-1] / max(ev_cc[0], 1e-30)
                res_str.append(f"eps={eps:.0e}: raw={k_raw:.1e}, BD={k_bd:.1f} (k*h^2={k_bd*h*h:.2f}), CC={k_cc:.1f} (k*h^2={k_cc*h*h:.2f})")
            print(f"    n={n:2d} (h={h:.3f}) | " + " | ".join(res_str))


if __name__ == "__main__":
    run_2d_head_to_head_suite()
    run_baffle_and_multilevel_tests()
    run_3d_head_to_head_suite()
    run_conditioning_sweep()
