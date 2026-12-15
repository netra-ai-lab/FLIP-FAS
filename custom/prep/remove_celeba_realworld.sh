#!/usr/bin/env bash
# Keep only in-house images in a real-world set: move every CelebA file out of real/ and fake/.
#
#   bash remove_celeba_realworld.sh                          # asks you to paste the data path, dry run
#   bash remove_celeba_realworld.sh "/path/to/data"          # dry run: counts only, nothing moved
#   bash remove_celeba_realworld.sh "/path/to/data" --apply  # move the files
#
# The path can be the folder that holds real/ and fake/, or its parent (one that holds data/real, data/fake).
# CelebA files are recognised by name (case-insensitive "celeba", e.g. crop__celeba_train__..., crop__celeba_test__...).
# Nothing is deleted: files go to removed_celeba/{real,fake}/ next to the data folder. To undo, move them back.
# Same rule as the one-off cleanup of 2026-12-04 (50,000 files, all from fake/).
set -euo pipefail

APPLY=0
SRC=""
for a in "$@"; do
  case "$a" in
    --apply) APPLY=1 ;;
    -h|--help) sed -n 2,11p "$0"; exit 0 ;;
    *) SRC="$a" ;;
  esac
done

if [[ -z "$SRC" ]]; then
  read -r -p "Paste the real-world data path: " SRC
fi
# tidy a pasted path: surrounding quotes, trailing spaces/slashes, leading ~
SRC="${SRC#"${SRC%%[![:space:]]*}"}"; SRC="${SRC%"${SRC##*[![:space:]]}"}"
SRC="${SRC#[\"\']}"; SRC="${SRC%[\"\']}"
SRC="${SRC/#\~/$HOME}"; SRC="${SRC%/}"

if [[ -d "$SRC/real" && -d "$SRC/fake" ]]; then
  DATA="$SRC"
elif [[ -d "$SRC/data/real" && -d "$SRC/data/fake" ]]; then
  DATA="$SRC/data"
else
  echo "Could not find real/ and fake/ in: $SRC (or in $SRC/data)" >&2; exit 1
fi
DATA="$(cd "$DATA" && pwd)"
OUT="$(dirname "$DATA")/removed_celeba"
echo "data folder:   $DATA"
echo "CelebA moves to: $OUT"

for c in real fake; do
  n=$(find "$DATA/$c" -maxdepth 1 -type f -iname '*celeba*' | wc -l)
  echo "$c: $(find "$DATA/$c" -maxdepth 1 -type f | wc -l) files, $n CelebA"
  if (( APPLY && n > 0 )); then
    mkdir -p "$OUT/$c"
    find "$DATA/$c" -maxdepth 1 -type f -iname '*celeba*' -print0 | xargs -0 -r mv -n -t "$OUT/$c/"
  fi
done

if (( APPLY )); then
  left=$(find "$DATA/real" "$DATA/fake" -maxdepth 1 -type f -iname '*celeb*' | wc -l)
  echo "after: real $(find "$DATA/real" -maxdepth 1 -type f | wc -l), fake $(find "$DATA/fake" -maxdepth 1 -type f | wc -l), names with 'celeb' left: $left"
  (( left == 0 )) || echo "WARNING: some 'celeb' files remain (same name already in $OUT?)" >&2
else
  echo "dry run: nothing moved. Add --apply to move the CelebA files."
fi

echo "remaining sources by filename prefix:"
for c in real fake; do
  echo "== $c"
  ls "$DATA/$c" | sed -E 's/^crop__//; s/__.*//; s/[0-9]+$//; s/_[0-9]+$//; s/\.(jpg|jpeg|png)$//I' | sort | uniq -c | sort -rn | head -12
done
