"""Paper 10 Benchmark 4: Commuting Cochain CMR Extensions (Joint-BD vs Coupled Cochain, Locality, U-Notch No-Go, Pockets, L=1 D-THB, 3D b_1=1 Rings, and Sliver Conditioning)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsqr

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
KERNELS_DIR = SCRIPTS_DIR / "kernels"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ledger_helper import log_paper10_run
from kernels.dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from kernels.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from kernels.p2_complex import _trimmed_deriv_matrix_1d, build_dthb_complex_2d
import kernels.verify_thm3b_cmr_head_to_head as cmr


def run_2d_locality_and_obstructions() -> Dict[str, Any]:
    out: Dict[str, Any] = {"corner": [], "circle_locality": [], "tilted_wall": [], "u_notch_nogo": [], "pockets": []}

    # 1. Corner Cut (3x3, p=1,2,3)
    act_c = {(i, j) for i in range(3) for j in range(3)}
    root_c = act_c - {(2, 2)}
    for p in (1, 2, 3):
        d = cmr.setup_2d_grid_cmr(3, 3, p, act_c, root_c)
        rbd = cmr.solve_joint_block_diag_2d(d)
        rcc = cmr.solve_coupled_cochain_2d(d)
        out["corner"].append({
            "p": p, "hS": list(d["hS"]),
            "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"], "bd_norm": rbd["norm"],
            "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"], "cc_norm": rcc["norm"],
        })

    # 2. Curved Circle (6x6, p=1,2) Locality Sweep
    act_circ = {(i, j) for i in range(6) for j in range(6) if ((i + 0.5 - 3.0) ** 2 + (j + 0.5 - 3.0) ** 2) < 2.9 ** 2}
    root_circ = {(i, j) for i in range(6) for j in range(6) if ((i + 0.5 - 3.0) ** 2 + (j + 0.5 - 3.0) ** 2) < 2.0 ** 2}
    for p in (1, 2):
        d = cmr.setup_2d_grid_cmr(6, 6, p, act_circ, root_circ)
        for rad in (None, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            rbd = cmr.solve_joint_block_diag_2d(d, radius=rad)
            rcc = cmr.solve_coupled_cochain_2d(d, radius=rad)
            out["circle_locality"].append({
                "p": p, "radius": "global" if rad is None else rad,
                "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"], "bd_norm": rbd["norm"],
                "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"], "cc_norm": rcc["norm"],
            })

    # 3. Tilted Straight Wall (12x5, p=1,2) Locality Sweep
    act_st = {(i, j) for i in range(12) for j in range(5) if j < 2.5 + 0.18 * i}
    root_st = {(i, j) for i in range(12) for j in range(5) if j + 1 < 2.5 + 0.18 * i}
    for p in (1, 2):
        d = cmr.setup_2d_grid_cmr(12, 5, p, act_st, root_st)
        for rad in (None, float(p + 1), float(p + 2), float(p + 3)):
            rbd = cmr.solve_joint_block_diag_2d(d, radius=rad)
            rcc = cmr.solve_coupled_cochain_2d(d, radius=rad)
            out["tilted_wall"].append({
                "p": p, "radius": "global" if rad is None else rad,
                "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"], "bd_norm": rbd["norm"],
                "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"], "cc_norm": rcc["norm"],
            })

    # 4. U-Notch Block-Diagonal No-Go vs Coupled Cochain
    u_cases = [
        ("3x3 U-notch {(1,0),(1,1)} p=1", 3, 3, 1, {(i, j) for i in range(3) for j in range(3)}, {(i, j) for i in range(3) for j in range(3)} - {(1, 0), (1, 1)}),
        ("5x4 U-notch {(2,0),(2,1)} p=2", 5, 4, 2, {(i, j) for i in range(5) for j in range(4)}, {(i, j) for i in range(5) for j in range(4)} - {(2, 0), (2, 1)}),
    ]
    for label, nx, ny, p, act, root in u_cases:
        d = cmr.setup_2d_grid_cmr(nx, ny, p, act, root)
        rbd = cmr.solve_joint_block_diag_2d(d)
        rcc = cmr.solve_coupled_cochain_2d(d)
        out["u_notch_nogo"].append({
            "label": label, "p": p, "hS": list(d["hS"]),
            "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"],
            "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"], "cc_norm": rcc["norm"],
        })

    # 5. Enclosed Pockets H^2(S) != 0 vs Opened Exit Path
    pocket_cases = [
        ("3x3 enclosed pocket p=1", 3, 3, 1, {(i, j) for i in range(3) for j in range(3)}, {(i, j) for i in range(3) for j in range(3)} - {(1, 1)}),
        ("4x4 enclosed 2x2 pocket p=2", 4, 4, 2, {(i, j) for i in range(4) for j in range(4)}, {(i, j) for i in range(4) for j in range(4)} - {(1, 1), (2, 1), (1, 2), (2, 2)}),
        ("3x3 pocket opened p=1", 3, 3, 1, {(i, j) for i in range(3) for j in range(3)}, {(i, j) for i in range(3) for j in range(3)} - {(1, 1), (1, 0)}),
    ]
    for label, nx, ny, p, act, root in pocket_cases:
        d = cmr.setup_2d_grid_cmr(nx, ny, p, act, root)
        rbd = cmr.solve_joint_block_diag_2d(d)
        rcc = cmr.solve_coupled_cochain_2d(d)
        out["pockets"].append({
            "label": label, "p": p, "hS": list(d["hS"]),
            "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"],
            "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"],
        })
    return out


def eval_dthb_complex_cmr(cpx, root_leaf_vids: set[int], label: str) -> Dict[str, Any]:
    def split_dthb_space(sp):
        dl_L = sp.levels[-1]
        fine_is_root = np.array([any(v in root_leaf_vids for v in verts) for verts in dl_L.dof_verts], dtype=bool)
        E = sp.extraction.toarray()
        masters, slaves = [], []
        for a in range(sp.n_dof):
            nz_f = np.flatnonzero(np.abs(E[a, :]) > 1e-13)
            if any(fine_is_root[f] for f in nz_f):
                masters.append(a)
            else:
                slaves.append(a)
        gl_L = sp.poset.levels[-1]
        x0, x1, y0, y1 = gl_L.bbox
        kx = open_uniform_knots(x0, x1, gl_L.nx, sp.px)
        ky = open_uniform_knots(y0, y1, gl_L.ny, sp.py)
        P_ten = np.kron(cmr.monomial_coords_1d(ky, sp.py), cmr.monomial_coords_1d(kx, sp.px)).T
        P_fine = P_ten[dl_L.dof_tensor, :]
        P_act, *_ = linalg.lstsq(E.T, P_fine)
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

    dms_max = max(
        float(np.max(np.abs(D0x[np.ix_(m1x, s0)]))) if (m1x and s0) else 0.0,
        float(np.max(np.abs(D0y[np.ix_(m1y, s0)]))) if (m1y and s0) else 0.0,
        float(np.max(np.abs(D1x[np.ix_(m2, s1x)]))) if (m2 and s1x) else 0.0,
        float(np.max(np.abs(D1y[np.ix_(m2, s1y)]))) if (m2 and s1y) else 0.0,
    )
    D0_SS = np.vstack([D0x[np.ix_(s1x, s0)], D0y[np.ix_(s1y, s0)]])
    D1_SS = np.hstack([D1x[np.ix_(s2, s1x)], D1y[np.ix_(s2, s1y)]])
    r0s, r1s = cmr.dense_rank(D0_SS), cmr.dense_rank(D1_SS)
    hS = [len(s0) - r0s, (len(s1x) + len(s1y) - r1s) - r0s, len(s2) - r1s]

    W0_cc = P0[s0, :] @ np.linalg.pinv(P0[m0, :], rcond=1e-12) if s0 else np.zeros((0, len(m0)))
    W2_cc = P2[s2, :] @ np.linalg.pinv(P2[m2, :], rcond=1e-12) if s2 else np.zeros((0, len(m2)))
    fake_data = {
        "m0": m0, "s0": s0, "m1x": m1x, "s1x": s1x, "m1y": m1y, "s1y": s1y, "m2": m2, "s2": s2,
        "P0": P0, "P1x": P1x, "P1y": P1y, "P2": P2, "W0_anc": W0_cc, "W2_anc": W2_cc,
        "D0x": D0x, "D0y": D0y, "D1x": D1x, "D1y": D1y,
        "gc0": {i: (0.0, 0.0) for i in range(cpx.V0.n_dof)},
        "gc1x": {i: (0.0, 0.0) for i in range(cpx.V1x.n_dof)},
        "gc1y": {i: (0.0, 0.0) for i in range(cpx.V1y.n_dof)},
        "gc2": {i: (0.0, 0.0) for i in range(cpx.V2.n_dof)},
        "D0_SS": D0_SS, "D1_SS": D1_SS, "hS": tuple(hS),
    }
    rbd = cmr.solve_joint_block_diag_2d(fake_data, radius=None)
    rcc = cmr.solve_coupled_cochain_2d(fake_data, radius=None)
    return {
        "label": label, "slave_dims": [len(s0), len(s1x) + len(s1y), len(s2)],
        "dms_max": dms_max, "hS": hS,
        "bd_comm": max(rbd["comm0"], rbd["comm1"]), "bd_poly": rbd["poly"], "bd_norm": rbd["norm"],
        "cc_comm": max(rcc["comm0"], rcc["comm1"]), "cc_poly": rcc["poly"], "cc_norm": rcc["norm"],
    }


def run_baffle_and_multilevel_suite() -> List[Dict[str, Any]]:
    rows = []
    dom_baf = Domain2D.from_boxes((0.0, 6.0, 0.0, 4.0), [(0.0, 6.0, 0.0, 4.0)], slits=[((0.0, 1.5), (3.5, 1.5))])
    pos_baf = build_graph_poset_2d(dom_baf, 6, 4, max_level=0, quad_order=2)
    gl0 = pos_baf.levels[0]
    U0 = [list(range(len(gl0.vertices)))]
    for p in (1, 2):
        cpx = build_dthb_complex_2d(pos_baf, p, U0, diversified=True)
        root_conn = {
            v.vid for v in gl0.vertices
            if not (v.cell_ij in {(0, 1), (1, 1)} and float(np.mean(v.quad_pts[:, 1])) < 1.5)
            and v.cell_ij != (5, 3)
        }
        rows.append(eval_dthb_complex_cmr(cpx, root_conn, f"Baffle connected root p={p}"))
        root_split = {v.vid for v in gl0.vertices if v.cell_ij[0] != 3}
        rows.append(eval_dthb_complex_cmr(cpx, root_split, f"Baffle severed root p={p}"))

    dom_box = Domain2D.from_boxes((0.0, 4.0, 0.0, 4.0), [(0.0, 4.0, 0.0, 4.0)])
    pos_L1 = build_graph_poset_2d(dom_box, 4, 4, max_level=1, quad_order=2)
    gl0_L1, gl1_L1 = pos_L1.levels[0], pos_L1.levels[1]
    U0_L1 = list(range(len(gl0_L1.vertices)))
    U1_L1 = [v.vid for v in gl1_L1.vertices if float(np.mean(v.quad_pts[:, 0])) > 2.0 and float(np.mean(v.quad_pts[:, 1])) > 2.0]
    root_L1 = {v.vid for v in gl1_L1.vertices if not (float(np.mean(v.quad_pts[:, 0])) > 3.5 and float(np.mean(v.quad_pts[:, 1])) > 2.0)}
    root_L1_cross = {v.vid for v in gl1_L1.vertices if float(np.mean(v.quad_pts[:, 0])) < 3.5}
    root_L1_straddle = {
        v.vid for v in gl1_L1.vertices
        if not (float(np.mean(v.quad_pts[:, 0])) > 1.5 and float(np.mean(v.quad_pts[:, 1])) > 3.0)
    }
    for p in (1, 2):
        cpx_L1 = build_dthb_complex_2d(pos_L1, p, [U0_L1, U1_L1], diversified=True)
        rows.append(eval_dthb_complex_cmr(cpx_L1, root_L1, f"L=1 D-THB fine-only p={p}"))
        rows.append(eval_dthb_complex_cmr(cpx_L1, root_L1_cross, f"L=1 D-THB cross hanging iface p={p}"))
        rows.append(eval_dthb_complex_cmr(cpx_L1, root_L1_straddle, f"L=1 D-THB corner straddle p={p}"))
    return rows


def solve_3d_case_struct(nx, ny, nz, p, active_cells, root_cells, label: str, run_joint_bd: bool) -> Dict[str, Any]:
    kx_p, ky_p, kz_p = open_uniform_knots(0.0, float(nx), nx, p), open_uniform_knots(0.0, float(ny), ny, p), open_uniform_knots(0.0, float(nz), nz, p)
    kx_m, ky_m, kz_m = open_uniform_knots(0.0, float(nx), nx, p - 1), open_uniform_knots(0.0, float(ny), ny, p - 1), open_uniform_knots(0.0, float(nz), nz, p - 1)
    Px_p, Py_p, Pz_p = cmr.monomial_coords_1d(kx_p, p), cmr.monomial_coords_1d(ky_p, p), cmr.monomial_coords_1d(kz_p, p)
    Px_m, Py_m, Pz_m = cmr.monomial_coords_1d(kx_m, p - 1), cmr.monomial_coords_1d(ky_m, p - 1), cmr.monomial_coords_1d(kz_m, p - 1)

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
                    (masters if any(c in root_cells for c in cells) else slaves).append(g)
        return masters, slaves, np.kron(Pz, np.kron(Py, Px)).T

    m0, s0, P0 = part3d(p, p, p, Px_p, Py_p, Pz_p)
    m1x, s1x, P1x = part3d(p - 1, p, p, Px_m, Py_p, Pz_p)
    m1y, s1y, P1y = part3d(p, p - 1, p, Px_p, Py_m, Pz_p)
    m1z, s1z, P1z = part3d(p, p, p - 1, Px_p, Py_p, Pz_m)
    m2x, s2x, P2x = part3d(p, p - 1, p - 1, Px_p, Py_m, Pz_m)
    m2y, s2y, P2y = part3d(p - 1, p, p - 1, Px_m, Py_p, Pz_m)
    m2z, s2z, P2z = part3d(p - 1, p - 1, p, Px_m, Py_m, Pz_p)
    m3, s3, P3 = part3d(p - 1, p - 1, p - 1, Px_m, Py_m, Pz_m)

    Dx, Dy, Dz = _trimmed_deriv_matrix_1d(0.0, float(nx), nx, p), _trimmed_deriv_matrix_1d(0.0, float(ny), ny, p), _trimmed_deriv_matrix_1d(0.0, float(nz), nz, p)
    Ix_p, Iy_p, Iz_p = np.eye(nx + p), np.eye(ny + p), np.eye(nz + p)
    Ix_m, Iy_m, Iz_m = np.eye(nx + p - 1), np.eye(ny + p - 1), np.eye(nz + p - 1)
    k3 = lambda A, B, C: np.kron(C, np.kron(B, A))
    D0x, D0y, D0z = k3(Dx, Iy_p, Iz_p), k3(Ix_p, Dy, Iz_p), k3(Ix_p, Iy_p, Dz)
    Cxy, Cxz = -k3(Ix_p, Iy_m, Dz), k3(Ix_p, Dy, Iz_m)
    Cyx, Cyz = k3(Ix_m, Iy_p, Dz), -k3(Dx, Iy_p, Iz_m)
    Czx, Czy = -k3(Ix_m, Dy, Iz_p), k3(Dx, Iy_m, Iz_p)
    D2x, D2y, D2z = k3(Dx, Iy_m, Iz_m), k3(Ix_m, Dy, Iz_m), k3(Ix_m, Iy_m, Dz)

    blk_D0 = lambda r1x, r1y, r1z, c0: np.vstack([D0x[np.ix_(r1x, c0)], D0y[np.ix_(r1y, c0)], D0z[np.ix_(r1z, c0)]])
    blk_D1 = lambda r2x, r2y, r2z, c1x, c1y, c1z: np.block([
        [np.zeros((len(r2x), len(c1x))), Cxy[np.ix_(r2x, c1y)], Cxz[np.ix_(r2x, c1z)]],
        [Cyx[np.ix_(r2y, c1x)], np.zeros((len(r2y), len(c1y))), Cyz[np.ix_(r2y, c1z)]],
        [Czx[np.ix_(r2z, c1x)], Czy[np.ix_(r2z, c1y)], np.zeros((len(r2z), len(c1z)))],
    ])
    blk_D2 = lambda r3, c2x, c2y, c2z: np.hstack([D2x[np.ix_(r3, c2x)], D2y[np.ix_(r3, c2y)], D2z[np.ix_(r3, c2z)]])

    D0_MM, D0_SM, D0_SS = blk_D0(m1x, m1y, m1z, m0), blk_D0(s1x, s1y, s1z, m0), blk_D0(s1x, s1y, s1z, s0)
    D1_MM, D1_SM, D1_SS = blk_D1(m2x, m2y, m2z, m1x, m1y, m1z), blk_D1(s2x, s2y, s2z, m1x, m1y, m1z), blk_D1(s2x, s2y, s2z, s1x, s1y, s1z)
    D2_MM, D2_SM, D2_SS = blk_D2(m3, m2x, m2y, m2z), blk_D2(s3, m2x, m2y, m2z), blk_D2(s3, s2x, s2y, s2z)

    r0m, r1m, r2m = cmr.dense_rank(D0_MM), cmr.dense_rank(D1_MM), cmr.dense_rank(D2_MM)
    nm1, nm2 = len(m1x) + len(m1y) + len(m1z), len(m2x) + len(m2y) + len(m2z)
    bM = [len(m0) - r0m, (nm1 - r1m) - r0m, (nm2 - r2m) - r1m, len(m3) - r2m]
    r0s, r1s, r2s = cmr.dense_rank(D0_SS), cmr.dense_rank(D1_SS), cmr.dense_rank(D2_SS)
    ns1, ns2 = len(s1x) + len(s1y) + len(s1z), len(s2x) + len(s2y) + len(s2z)
    hS = [len(s0) - r0s, (ns1 - r1s) - r0s, (ns2 - r2s) - r1s, len(s3) - r2s]

    P1_M, P1_S = linalg.block_diag(P1x[m1x, :], P1y[m1y, :], P1z[m1z, :]), linalg.block_diag(P1x[s1x, :], P1y[s1y, :], P1z[s1z, :])
    P2_M, P2_S = linalg.block_diag(P2x[m2x, :], P2y[m2y, :], P2z[m2z, :]), linalg.block_diag(P2x[s2x, :], P2y[s2y, :], P2z[s2z, :])

    anc3d = {c: min(root_cells, key=lambda r: abs(r[0] - c[0]) + abs(r[1] - c[1]) + abs(r[2] - c[2])) for c in active_cells - root_cells}

    def single_anchor_W3d(px, py, pz, masters, slaves, P_full):
        if not slaves:
            return np.zeros((0, len(masters)))
        nbx, nby, nbz = nx + px, ny + py, nz + pz
        m_map = {g: k for k, g in enumerate(masters)}
        W = np.zeros((len(slaves), len(masters)))
        for r, s in enumerate(slaves):
            ix, rem = s % nbx, s // nbx
            iy, iz = rem % nby, rem // nby
            cx0, cx1 = bspline_1d_support_cells(ix, nx, px)
            cy0, cy1 = bspline_1d_support_cells(iy, ny, py)
            cz0, cz1 = bspline_1d_support_cells(iz, nz, pz)
            scells = [(cx, cy, cz) for cz in range(cz0, cz1) for cy in range(cy0, cy1) for cx in range(cx0, cx1) if (cx, cy, cz) in active_cells]
            ai, aj, ak = anc3d[scells[0]]
            a_dofs = [(ai + lx) + nbx * ((aj + ly) + nby * (ak + lz)) for lz in range(pz + 1) for ly in range(py + 1) for lx in range(px + 1)]
            w = linalg.solve(P_full[a_dofs, :].T, P_full[s, :])
            for gm, wv in zip(a_dofs, w):
                W[r, m_map[gm]] = wv
        return W

    W0 = single_anchor_W3d(p, p, p, m0, s0, P0)
    W3 = single_anchor_W3d(p - 1, p - 1, p - 1, m3, s3, P3)
    R1 = D0_SM + D0_SS @ W0
    B_R1, C_R1 = np.hstack([D0_MM, P1_M]), np.hstack([R1, P1_S])
    W1_old = C_R1 @ np.linalg.pinv(B_R1, rcond=1e-12)

    _, _, Vt1m = linalg.svd(D1_MM, full_matrices=True)
    ker_D1M = Vt1m[r1m:, :].T
    U0m, _, _ = linalg.svd(D0_MM, full_matrices=False)
    Q_imD0 = U0m[:, :r0m]
    H_raw = ker_D1M - Q_imD0 @ (Q_imD0.T @ ker_D1M)
    Uh_raw, sh_raw, _ = linalg.svd(H_raw, full_matrices=False)
    rk_H = int(np.sum(sh_raw > 1e-10 * max(1.0, float(sh_raw[0]) if len(sh_raw) else 1.0)))
    H_actual = Uh_raw[:, :rk_H]

    U_B1, s_B1, _ = linalg.svd(B_R1, full_matrices=True)
    rk_B1 = int(np.sum(s_B1 > 1e-11 * max(1.0, float(s_B1[0]))))
    Q_B1 = U_B1[:, :rk_B1]
    H_tilde = H_actual - Q_B1 @ (Q_B1.T @ H_actual)
    if rk_H > 0:
        H_tilde_pinv = np.linalg.pinv(H_tilde, rcond=1e-12)
        Y1 = np.linalg.pinv(D1_SS, rcond=1e-12) @ (-(D1_SM + D1_SS @ W1_old) @ H_actual)
        W1_rep = np.add(W1_old, Y1 @ H_tilde_pinv, out=np.empty_like(W1_old))
    else:
        W1_rep = W1_old

    def finish_step2(W1_in):
        R2_r = D1_SM + D1_SS @ W1_in
        R2_l = W3 @ D2_MM - D2_SM
        B_R2, C_R2 = np.hstack([D1_MM, P2_M]), np.hstack([R2_r, P2_S])
        X0_2 = C_R2 @ np.linalg.pinv(B_R2, rcond=1e-12)
        U_B2, s_B2, _ = linalg.svd(B_R2, full_matrices=True)
        rk2 = int(np.sum(s_B2 > 1e-11 * max(1.0, float(s_B2[0]))))
        Q_perp2 = U_B2[:, rk2:]
        Y2 = np.linalg.pinv(D2_SS, rcond=1e-12) @ ((R2_l - D2_SS @ X0_2) @ Q_perp2) if D2_SS.size else np.zeros((ns2, Q_perp2.shape[1]))
        W2 = X0_2 + Y2 @ Q_perp2.T
        c0 = float(np.max(np.abs(W1_in @ D0_MM - R1))) if R1.size else 0.0
        c1 = float(np.max(np.abs(W2 @ D1_MM - R2_r))) if R2_r.size else 0.0
        c2 = float(np.max(np.abs(D2_SS @ W2 - R2_l))) if R2_l.size else 0.0
        p1 = float(np.max(np.abs(W1_in @ P1_M - P1_S))) if P1_S.size else 0.0
        p2 = float(np.max(np.abs(W2 @ P2_M - P2_S))) if P2_S.size else 0.0
        return max(c0, c1, c2), max(p1, p2), float(linalg.norm(W1_in, 2)) if W1_in.size else 0.0, float(linalg.norm(W2, 2)) if W2.size else 0.0

    old_comm, old_poly, _, _ = finish_step2(W1_old)
    rep_comm, rep_poly, nw1, nw2 = finish_step2(W1_rep)

    bd_res = None
    bd_norm = None
    if run_joint_bd:
        shapes = [(len(s0), len(m0)), (len(s1x), len(m1x)), (len(s1y), len(m1y)), (len(s1z), len(m1z)),
                  (len(s2x), len(m2x)), (len(s2y), len(m2y)), (len(s2z), len(m2z)), (len(s3), len(m3))]
        offs = [0]
        for sh in shapes:
            offs.append(offs[-1] + sh[0] * sh[1])
        rows, cols, vals, rhs = [], [], [], []
        eq = 0
        vid = lambda k_b, i, j: offs[k_b] + i * shapes[k_b][1] + j
        def add_p3(k_b, P_M, P_S):
            nonlocal eq
            for i in range(P_S.shape[0]):
                for c in range(P_S.shape[1]):
                    for j in np.flatnonzero(np.abs(P_M[:, c]) > 1e-14):
                        rows.append(eq); cols.append(vid(k_b, i, int(j))); vals.append(float(P_M[j, c]))
                    rhs.append(float(P_S[i, c])); eq += 1
        def add_syl3(k_t, k_b, D_MM, D_SM, D_SS):
            nonlocal eq
            for i in range(D_SM.shape[0]):
                nz_b = np.flatnonzero(np.abs(D_SS[i, :]) > 1e-14)
                for j in range(D_SM.shape[1]):
                    nz_t = np.flatnonzero(np.abs(D_MM[:, j]) > 1e-14)
                    if len(nz_t) == 0 and len(nz_b) == 0 and abs(D_SM[i, j]) < 1e-14:
                        continue
                    for k in nz_t: rows.append(eq); cols.append(vid(k_t, i, int(k))); vals.append(float(D_MM[k, j]))
                    for k in nz_b: rows.append(eq); cols.append(vid(k_b, int(k), j)); vals.append(float(-D_SS[i, k]))
                    rhs.append(float(D_SM[i, j])); eq += 1
        add_p3(0, P0[m0, :], P0[s0, :]); add_p3(1, P1x[m1x, :], P1x[s1x, :]); add_p3(2, P1y[m1y, :], P1y[s1y, :]); add_p3(3, P1z[m1z, :], P1z[s1z, :])
        add_p3(4, P2x[m2x, :], P2x[s2x, :]); add_p3(5, P2y[m2y, :], P2y[s2y, :]); add_p3(6, P2z[m2z, :], P2z[s2z, :]); add_p3(7, P3[m3, :], P3[s3, :])
        add_syl3(1, 0, D0x[np.ix_(m1x, m0)], D0x[np.ix_(s1x, m0)], D0x[np.ix_(s1x, s0)])
        add_syl3(2, 0, D0y[np.ix_(m1y, m0)], D0y[np.ix_(s1y, m0)], D0y[np.ix_(s1y, s0)])
        add_syl3(3, 0, D0z[np.ix_(m1z, m0)], D0z[np.ix_(s1z, m0)], D0z[np.ix_(s1z, s0)])
        add_syl3(4, 2, Cxy[np.ix_(m2x, m1y)], Cxy[np.ix_(s2x, m1y)], Cxy[np.ix_(s2x, s1y)])
        add_syl3(4, 3, Cxz[np.ix_(m2x, m1z)], Cxz[np.ix_(s2x, m1z)], Cxz[np.ix_(s2x, s1z)])
        add_syl3(5, 1, Cyx[np.ix_(m2y, m1x)], Cyx[np.ix_(s2y, m1x)], Cyx[np.ix_(s2y, s1x)])
        add_syl3(5, 3, Cyz[np.ix_(m2y, m1z)], Cyz[np.ix_(s2y, m1z)], Cyz[np.ix_(s2y, s1z)])
        add_syl3(6, 1, Czx[np.ix_(m2z, m1x)], Czx[np.ix_(s2z, m1x)], Czx[np.ix_(s2z, s1x)])
        add_syl3(6, 2, Czy[np.ix_(m2z, m1y)], Czy[np.ix_(s2z, m1y)], Czy[np.ix_(s2z, s1y)])
        add_syl3(7, 4, D2x[np.ix_(m3, m2x)], D2x[np.ix_(s3, m2x)], D2x[np.ix_(s3, s2x)])
        add_syl3(7, 5, D2y[np.ix_(m3, m2y)], D2y[np.ix_(s3, m2y)], D2y[np.ix_(s3, s2y)])
        add_syl3(7, 6, D2z[np.ix_(m3, m2z)], D2z[np.ix_(s3, m2z)], D2z[np.ix_(s3, s2z)])
        A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(eq, offs[-1]))
        b_vec = np.asarray(rhs, dtype=float)
        sol = lsqr(A_sp, b_vec, atol=1e-14, btol=1e-14, iter_lim=40000)[0]
        bd_res = float(np.max(np.abs(A_sp @ sol - b_vec))) if eq > 0 else 0.0
        bd_norm = float(linalg.norm(sol))

    return {
        "label": label, "p": p, "bM": bM, "hS": hS, "dim_H_M_1": rk_H,
        "cc_no_hm1_comm": old_comm, "cc_repaired_comm": rep_comm, "cc_repaired_poly": rep_poly,
        "norm_W1": nw1, "norm_W2": nw2, "bd_res": bd_res, "bd_norm": bd_norm,
    }


def run_3d_suite() -> List[Dict[str, Any]]:
    rows = []
    act2 = {(i, j, k) for i in range(2) for j in range(2) for k in range(2)}
    for p in (1, 2):
        rows.append(solve_3d_case_struct(2, 2, 2, p, act2, act2 - {(1, 1, 1)}, "3D corner 2x2x2", run_joint_bd=True))
    act_r1 = {(i, j, k) for i in range(5) for j in range(5) for k in range(2) if not (i == 2 and j == 2)}
    root_r1 = {(i, j, k) for i in range(1, 4) for j in range(1, 4) for k in range(2) if not (i == 2 and j == 2)}
    rows.append(solve_3d_case_struct(5, 5, 2, 1, act_r1, root_r1, "3D ring 5x5x2 (b1=1)", run_joint_bd=True))
    act_r2 = {(i, j, k) for i in range(7) for j in range(7) for k in range(2) if not (2 <= i <= 4 and 2 <= j <= 4)}
    root_r2 = {(i, j, k) for i in range(1, 6) for j in range(1, 6) for k in range(2) if not (2 <= i <= 4 and 2 <= j <= 4)}
    rows.append(solve_3d_case_struct(7, 7, 2, 2, act_r2, root_r2, "3D ring 7x7x2 sym (b1=1)", run_joint_bd=False))
    root_r2_c = root_r2 - {(1, 1, 0), (1, 1, 1), (5, 5, 0), (5, 5, 1)}
    rows.append(solve_3d_case_struct(7, 7, 2, 2, act_r2, root_r2_c, "3D ring 7x7x2 cut-corners (b1=1)", run_joint_bd=False))
    return rows


def run_conditioning_sweep_struct() -> List[Dict[str, Any]]:
    rows = []
    for p in (1, 2):
        for n in (4, 6, 8, 10):
            h = 1.0 / n
            act = {(i, j) for i in range(n) for j in range(n)}
            root = act - {(n - 1, n - 1)}
            d = cmr.setup_2d_grid_cmr(n, n, p, act, root)
            rbd = cmr.solve_joint_block_diag_2d(d)
            rcc = cmr.solve_coupled_cochain_2d(d)

            kx_p, ky_p = open_uniform_knots(0.0, 1.0, n, p), open_uniform_knots(0.0, 1.0, n, p)
            kx_m, ky_m = open_uniform_knots(0.0, 1.0, n, p - 1), open_uniform_knots(0.0, 1.0, n, p - 1)
            nb_p, nb_m = n + p, n + p - 1
            gp, gw = _gauss_1d(p + 2)
            nm1x, nm1y = len(d["m1x"]), len(d["m1y"])
            ns1x = len(d["s1x"])
            nm1 = nm1x + nm1y
            n1 = nm1 + ns1x + len(d["s1y"])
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
                Ex, Ey, rot = np.zeros((Q, n1)), np.zeros((Q, n1)), np.zeros((Q, n1))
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
            E1_bd = np.vstack([np.eye(nm1), rbd["W1"]])
            E1_cc = np.vstack([np.eye(nm1), rcc["W1"]])

            for eps in (1.0, 1e-3, 1e-6):
                H_cut = assemble_cell(n - 1, n - 1, (n - 1) * h, (n - 1 + eps) * h, (n - 1) * h, (n - 1 + eps) * h)
                S_tot = np.add(H_root, H_cut, out=np.empty_like(H_root))
                H_tot = 0.5 * np.add(S_tot, S_tot.T, out=np.empty_like(S_tot))
                ev_raw = linalg.eigvalsh(H_tot)
                ev_bd = linalg.eigvalsh(E1_bd.T @ H_tot @ E1_bd)
                ev_cc = linalg.eigvalsh(E1_cc.T @ H_tot @ E1_cc)
                k_raw = float(ev_raw[-1] / max(ev_raw[0], 1e-30))
                k_bd = float(ev_bd[-1] / max(ev_bd[0], 1e-30))
                k_cc = float(ev_cc[-1] / max(ev_cc[0], 1e-30))
                rows.append({
                    "p": p, "n": n, "h": h, "eps": eps,
                    "k_raw": k_raw, "k_bd": k_bd, "k_bd_h2": k_bd * h * h,
                    "k_cc": k_cc, "k_cc_h2": k_cc * h * h,
                })
    return rows


def main() -> None:
    t0 = time.time()
    s2d = run_2d_locality_and_obstructions()
    baffle_ml = run_baffle_and_multilevel_suite()
    s3d = run_3d_suite()
    cond = run_conditioning_sweep_struct()

    payload = {
        "suite_2d": s2d,
        "baffle_and_multilevel": baffle_ml,
        "suite_3d": s3d,
        "conditioning": cond,
        "runtime_s": round(time.time() - t0, 2),
    }
    out_path = PAPER_DIR / "generated" / "bench4_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    script_path = Path(__file__).resolve()
    extra = [KERNELS_DIR / "verify_thm3b_cmr_head_to_head.py"]

    un1 = s2d["u_notch_nogo"][0]
    circ_p2_loc = [r for r in s2d["circle_locality"] if r["p"] == 2 and r["radius"] == 2.5][0]
    l1_p2_cross = [r for r in baffle_ml if "cross" in r["label"] and "p=2" in r["label"]][0]
    rk_2d = log_paper10_run(
        case_id="bench4_cmr_2d_and_multilevel",
        params={"cases": len(baffle_ml) + len(s2d["u_notch_nogo"])},
        metrics={
            "unotch_p1_bd_comm": un1["bd_comm"],
            "unotch_p1_cc_comm": un1["cc_comm"],
            "circle_p2_r25_cc_comm": circ_p2_loc["cc_comm"],
            "circle_p2_r25_bd_comm": circ_p2_loc["bd_comm"],
            "l1_p2_cross_dms_max": l1_p2_cross["dms_max"],
            "l1_p2_cross_cc_comm": l1_p2_cross["cc_comm"],
            "pocket_p1_h2": s2d["pockets"][0]["hS"][2],
            "pocket_p1_bd_comm": s2d["pockets"][0]["bd_comm"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )

    r_772_cut = [r for r in s3d if "cut-corners" in r["label"]][0]
    c_p2_n10_e6 = [r for r in cond if r["p"] == 2 and r["n"] == 10 and r["eps"] == 1e-6][0]
    rk_3d = log_paper10_run(
        case_id="bench4_cmr_3d_and_conditioning",
        params={"max_eps_inv": 1e6},
        metrics={
            "ring_772_old_comm": r_772_cut["cc_no_hm1_comm"],
            "ring_772_repaired_comm": r_772_cut["cc_repaired_comm"],
            "ring_772_repaired_poly": r_772_cut["cc_repaired_poly"],
            "cond_p2_n10_eps1e6_raw": c_p2_n10_e6["k_raw"],
            "cond_p2_n10_eps1e6_cc": c_p2_n10_e6["k_cc"],
            "cond_p2_n10_eps1e6_cc_h2": c_p2_n10_e6["k_cc_h2"],
            "cond_p2_n10_eps1e6_bd": c_p2_n10_e6["k_bd"],
        },
        script_path=script_path,
        extra_input_files=extra,
    )
    print(f"Bench4 saved to {out_path} in {payload['runtime_s']}s")
    print(f"  Logged runs: {rk_2d[:10]}, {rk_3d[:10]}")
    print("  U-Notch No-Go:", s2d["u_notch_nogo"])
    print("  3D 7x7x2 cut-corners:", r_772_cut)
    print("  Cond p=2 n=10 eps=1e-6:", c_p2_n10_e6)


if __name__ == "__main__":
    main()
