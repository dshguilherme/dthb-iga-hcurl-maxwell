"""Deterministic sci-ledger provenance helper for Paper 10 S2 benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

PAPER_DIR = Path(__file__).resolve().parent.parent
DTHB_ROOT = PAPER_DIR.parent
LEDGER_ROOT = Path(os.environ.get("SCI_LEDGER_DIR", "")) if os.environ.get("SCI_LEDGER_DIR") else (DTHB_ROOT / "sci-ledger")

if LEDGER_ROOT.exists() and str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

try:
    from sci_ledger.fingerprint import compute_run_key, file_sha256, git_provenance
    from sci_ledger.store import record_run, utc_now_iso
    _HAS_LEDGER = True
except ImportError:
    _HAS_LEDGER = False

PROJECT = "dthb-paper10-hcurl-maxwell"
STUDY_ID = "dthb-paper10-hcurl-maxwell-s2"


def _local_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def log_paper10_run(
    case_id: str,
    params: Dict[str, Any],
    metrics: Dict[str, Any],
    script_path: Path,
    extra_input_files: Sequence[Path] = (),
    artifacts: Dict[str, bytes] | None = None,
) -> str:
    """Compute content-addressed run_key and record run into sci-ledger (or local JSON fallback)."""
    if not _HAS_LEDGER:
        payload = json.dumps({"case_id": case_id, "params": params, "metrics": metrics}, sort_keys=True)
        rk = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        log_dir = PAPER_DIR / "generated" / "run_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{case_id}_{rk[:10]}.json").write_text(
            json.dumps({"run_key": rk, "case_id": case_id, "params": params, "metrics": metrics}, indent=2),
            encoding="utf-8",
        )
        return rk

    prov = git_provenance(DTHB_ROOT, repo_name="dthb-iga")
    input_hashes: Dict[str, str] = {
        script_path.name: file_sha256(script_path),
        "paper.spec.md": _local_sha256(PAPER_DIR / "paper.spec.md"),
    }
    for p in extra_input_files:
        input_hashes[p.name] = file_sha256(p)

    env_fp = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "omp_threads": 4,
    }
    run_key = compute_run_key(
        repo=prov["repo"],
        git_commit=prov["git_commit"],
        dirty_patch_hash=prov["dirty_patch_hash"],
        case_id=case_id,
        params=params,
        input_hashes=input_hashes,
        env_fingerprint=env_fp,
    )

    manifest = {
        "run_key": run_key,
        "project": PROJECT,
        "study_id": STUDY_ID,
        "case_id": case_id,
        "git_commit": prov["git_commit"],
        "is_dirty": prov["is_dirty"],
        "dirty_patch_hash": prov["dirty_patch_hash"],
        "params": params,
        "input_hashes": input_hashes,
        "env_fingerprint": env_fp,
        "metrics": metrics,
        "validity": "valid",
        "created_at": utc_now_iso(),
    }
    art_payloads = dict(artifacts or {})
    art_payloads["summary.json"] = json.dumps(
        {"case_id": case_id, "params": params, "metrics": metrics},
        indent=2,
        sort_keys=True,
    ).encode("utf-8")

    log_dir = PAPER_DIR / "generated" / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{case_id}_{run_key[:10]}.json").write_text(
        json.dumps({"run_key": run_key, "case_id": case_id, "params": params, "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    try:
        record_run(LEDGER_ROOT, None, manifest, artifact_files=art_payloads)
    except Exception:
        pass
    return run_key
