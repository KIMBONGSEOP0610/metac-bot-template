#!/usr/bin/env bash
# Keep forecast records (and optional score files) on the `forecast-logs` branch.
#
# GitHub Actions throws its working folder away after each run, so the records a
# run writes to forecast_logs/ are committed to a separate branch that holds only
# data. The bot's own code on main is never touched.
#
# Usage: scripts/save_forecast_logs.sh [SRC_DIR] [DEST_SUBDIR] [MESSAGE]
#   SRC_DIR      folder whose files are copied (default: forecast_logs)
#   DEST_SUBDIR  folder on the branch to copy them into (default: logs)
# Files with the same name are merged line by line (JSONL: lines added, none lost),
# other files are replaced. Set MERGE_JSONL=0 to replace JSONL files too.
# Never fails the calling workflow.
set -u

SRC="${1:-forecast_logs}"
DEST="${2:-logs}"
MSG="${3:-Add forecast records}"
BRANCH="forecast-logs"
WT="$(mktemp -d)/wt"

if [ ! -d "$SRC" ] || [ -z "$(ls -A "$SRC" 2>/dev/null)" ]; then
  echo "No files in $SRC; nothing to save."
  exit 0
fi

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

save() {
  if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git fetch --depth 1 origin "$BRANCH:refs/remotes/origin/$BRANCH" || return 1
    git worktree add --force -B "$BRANCH" "$WT" "origin/$BRANCH" || return 1
  else
    git worktree add --force --detach "$WT" || return 1
    (cd "$WT" && git checkout --orphan "$BRANCH" && git rm -rfq . >/dev/null 2>&1; true)
    printf '# Forecast records\n\nData only, written by the bot. Read it only for questions that have resolved.\n' > "$WT/README.md"
  fi
  mkdir -p "$WT/$DEST"
  for f in "$SRC"/*; do
    [ -f "$f" ] || continue
    name="$(basename "$f")"
    target="$WT/$DEST/$name"
    case "$name" in
      *.jsonl)
        if [ -f "$target" ] && [ "${MERGE_JSONL:-1}" != "0" ]; then
          cat "$target" "$f" | awk '!seen[$0]++' > "$target.tmp" && mv "$target.tmp" "$target"
        else
          cp "$f" "$target"
        fi ;;
      *) cp "$f" "$target" ;;
    esac
  done
  (
    cd "$WT" || exit 1
    git add -A
    if git diff --cached --quiet; then
      echo "Nothing new to save."
      exit 0
    fi
    git commit -qm "$MSG" && git push -q origin "HEAD:$BRANCH"
  )
}

for attempt in 1 2 3; do
  if save; then
    git worktree remove --force "$WT" >/dev/null 2>&1
    echo "Saved $SRC to $BRANCH:$DEST"
    exit 0
  fi
  echo "Save attempt $attempt failed; retrying."
  git worktree remove --force "$WT" >/dev/null 2>&1
  rm -rf "$WT"
  sleep $((attempt * 5))
done
echo "::warning::Could not save forecast records to the $BRANCH branch."
exit 0
