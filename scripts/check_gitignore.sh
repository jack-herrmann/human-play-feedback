#!/usr/bin/env bash
# Pre-publication check: secrets and generated outputs must be ignored, and nothing
# that looks like a credential may be tracked. Run from anywhere: scripts/check_gitignore.sh
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0

# 1. Representative secret / generated paths must be ignored.
for p in .env .env.local secrets.pem .venv/x src/humanplay/__pycache__/x.pyc \
         data/fresh/run/outcomes.jsonl data/archive/x.jsonl \
         data/derived/fresh/x.json data/derived/archived/x.json \
         traces/fresh/x.jsonl traces/archive/x.jsonl; do
  git check-ignore -q "$p" || { echo "NOT IGNORED: $p"; fail=1; }
done

# 2. Placeholders and the env template must stay trackable.
for p in .env.example data/fresh/.gitkeep traces/README.md; do
  if git check-ignore -q "$p"; then echo "WRONGLY IGNORED: $p"; fail=1; fi
done

# 3. No tracked file may be covered by an ignore rule.
tracked_ignored="$(git ls-files -ci --exclude-standard)"
[ -z "$tracked_ignored" ] || { echo "TRACKED BUT IGNORED:"; echo "$tracked_ignored"; fail=1; }

# 4. No tracked file may contain a credential-shaped string (file names only, never the match).
pattern='sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY'
hits="$(git grep -lIE -e "$pattern" -- . ':!scripts/check_gitignore.sh' || true)"
[ -z "$hits" ] || { echo "POSSIBLE SECRET IN:"; echo "$hits"; fail=1; }

[ "$fail" -eq 0 ] && echo "gitignore check: ok"
exit "$fail"
