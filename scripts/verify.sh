#!/usr/bin/env bash
# Local verification gate for bangladesh-rice-seasons:
# lint + shell syntax + notebook JSON + automated tests + privacy/path/secret scan + link check.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Ruff lint check..."
uv run ruff check ricemap scripts tests

echo "[2/6] Shell script syntax check..."
bash -n scripts/get_labels.sh scripts/verify.sh

echo "[3/6] Notebook JSON check..."
uv run python -c "import json; nb = json.load(open('notebooks/national_run.ipynb')); assert len(nb['cells']) >= 1"

echo "[4/6] Automated test suite (pytest)..."
uv run pytest -v

echo "[5/6] Privacy, hardcoded path, and secret leak scan..."
PATTERN='(/Users/|/home/|@gmail\.com|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)'
if grep -rnE "$PATTERN" . \
    --exclude-dir=.git \
    --exclude-dir=.venv \
    --exclude-dir=.pytest_cache \
    --exclude-dir=__pycache__ \
    --exclude-dir=.ruff_cache \
    --exclude=uv.lock \
    --exclude=verify.sh; then
  echo "ERROR: Privacy/path/secret leak pattern detected above." >&2
  exit 1
fi
echo "Clean: zero hardcoded paths, personal emails, or secrets detected."

echo "[6/6] Relative markdown link verification..."
uv run python - <<'PY'
import re
from pathlib import Path

md_files = [Path("README.md"), Path("data/bbs/CHECKS.md")]
link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
broken = []

for md in md_files:
    text = md.read_text(encoding="utf-8")
    for raw_target in link_re.findall(text):
        target = raw_target.strip().split()[0]
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_path = target.split("#", 1)[0]
        if not rel_path:
            continue
        resolved = (md.parent / rel_path).resolve()
        if not resolved.exists():
            broken.append((str(md), raw_target))

if broken:
    for md, tgt in broken:
        print(f"BROKEN LINK in {md}: {tgt}")
    raise SystemExit(1)
print("Clean: all relative markdown links resolve.")
PY

echo "ALL CHECKS PASSED."
