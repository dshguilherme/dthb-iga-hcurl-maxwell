"""Automated manuscript prose, typography, citation, D84, and acronym hygiene audit."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_TEX = ROOT / "main.tex"
BIB_FILE = ROOT / "references.bib"

BANNED_SLOP = [
    "delve", "crucial", "pivotal", "leverage", "utilize", "utilizes", "utilized",
    "moreover", "furthermore", "additionally", "it is worth noting", "notably",
    "landscape", "paradigm", "holistic", "synergy", "underscore", "underscores",
    "groundbreaking", "tapestry", "foster", "embark", "spearhead", "robust",
]

RAW_IDS = [
    "Mod-R2-1", "Mod-R2-2", "Mod-R2-3", "Option B+", "H1-ConsNK-Sing",
    "Route A", "Route B", "Carbon-High", "Opus 5.5",
]

CAPTION_CLICHES = [
    "Overview of", "Schematic of", "Illustration of", "Summary of", "Comparison of",
]


def strip_math_and_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        idx = line.find("%")
        if idx >= 0 and (idx == 0 or line[idx - 1] != "\\"):
            line = line[:idx]
        lines.append(line)
    clean = "\n".join(lines)
    clean = re.sub(r"\$\$.*?\$\$", " ", clean, flags=re.S)
    clean = re.sub(r"\\\[.*?\\\]", " ", clean, flags=re.S)
    clean = re.sub(r"\$[^$]*\$", " ", clean)
    return clean


def main() -> int:
    tex = MAIN_TEX.read_text(encoding="utf-8")
    bib = BIB_FILE.read_text(encoding="utf-8")
    prose = strip_math_and_comments(tex)
    errors = []

    # 1. D84 singular first-person pronouns outside math
    d84_hits = re.findall(r"\b(I|I'm|I'll|I've|I'd|me|my|mine|myself)\b", prose)
    if d84_hits:
        errors.append(f"D84 singular pronouns found: {d84_hits}")

    # 2. Banned AI-slop vocabulary
    for word in BANNED_SLOP:
        if re.search(r"\b" + re.escape(word) + r"\b", prose, flags=re.I):
            errors.append(f"Banned slop word found: {word}")

    # 3. Raw internal IDs
    for rid in RAW_IDS:
        if rid in tex:
            errors.append(f"Raw internal ID found in main.tex: {rid}")

    # 4. Typography: straight double quotes, bare 1e- notation, bare NxM, stacked ---
    if re.search(r'(?<!\\)"', tex):
        errors.append("Straight double quote found in main.tex")
    if re.search(r"(?<![A-Za-z0-9_\\])1e[-+]?\d+", prose):
        errors.append("Bare 1e- notation found in prose")
    if re.search(r"\b\d+x\d+\b", prose):
        errors.append("Bare NxM grid notation found in prose")
    if prose.count("---") > 0:
        # Allow --- inside tables/macros, check main.tex prose directly
        for ln, l in enumerate(tex.splitlines(), 1):
            if "---" in l and not l.strip().startswith("%"):
                errors.append(f"Em-dash triple --- found on line {ln} (use --)")

    # 5. Caption cliches
    for m in re.finditer(r"\\caption\{([^}]+)\}", tex):
        cap = m.group(1).strip()
        for cl in CAPTION_CLICHES:
            if cap.startswith(cl):
                errors.append(f"Caption cliche '{cl}' in: {cap[:60]}")

    # 6. Cited keys == Defined BibTeX keys
    cited = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cited.add(k.strip())
    defined = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
    if cited - defined:
        errors.append(f"Undefined citations: {sorted(cited - defined)}")
    if defined - cited:
        errors.append(f"Unused BibTeX entries: {sorted(defined - cited)}")

    # 7. Acronym expansion in main body (after \end{abstract})
    body = tex.split(r"\end{abstract}", 1)[1]
    acronyms = ["THB", "PEC", "CMR", "DCP", "DOF", "TE", "TM", "TEM", "DtN", "IBP", "SPD"]
    for acr in acronyms:
        if acr not in body:
            errors.append(f"Acronym {acr} not found in main body")

    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print(f"HYGIENE_AUDIT_PASSED (cited={len(cited)}, defined={len(defined)}, 0 errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
