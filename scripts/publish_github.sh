#!/usr/bin/env bash
set -euo pipefail
OWNER="${GITHUB_OWNER:-udanish50}"
REPO="${GITHUB_REPO:?GITHUB_REPO is required}"
VIS="${GITHUB_VISIBILITY:-public}"
BRANCH="${GITHUB_BRANCH:-main}"

if ! command -v gh >/dev/null 2>&1; then
  echo "GitHub CLI (gh) is required."
  exit 1
fi
LOGIN="$(gh api user --jq '.login')"
if [ "$LOGIN" != "$OWNER" ]; then
  echo "Authenticated GitHub account is $LOGIN; expected $OWNER."
  exit 1
fi

git init -b "$BRANCH" 2>/dev/null || true
git checkout -B "$BRANCH"
git add -A
if ! git diff --cached --quiet; then
  git commit -m "Research software release"
fi

if gh repo view "$OWNER/$REPO" >/dev/null 2>&1; then
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://github.com/$OWNER/$REPO.git"
  git fetch origin "$BRANCH" || true
  git push -u origin "$BRANCH"
else
  gh repo create "$OWNER/$REPO" --"$VIS" --source=. --remote=origin --push
fi

echo "Uploaded: https://github.com/$OWNER/$REPO"
