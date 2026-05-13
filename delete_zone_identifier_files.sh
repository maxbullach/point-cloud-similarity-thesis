#!/usr/bin/env bash
set -euo pipefail

# Defaults to both workspace roots if no paths are provided.
if [[ $# -gt 0 ]]; then
  targets=("$@")
else
  targets=(
    "/home/max/cloudcompare"
    "/mnt/c/Users/bulla/OneDrive/Obsidian/PointCloudSimilarity"
  )
fi

total_deleted=0

for dir in "${targets[@]}"; do
  if [[ ! -d "$dir" ]]; then
    echo "Skipping missing directory: $dir"
    continue
  fi

  count=$(find "$dir" -type f -name '*Zone.Identifier' -print | wc -l)

  if (( count > 0 )); then
    find "$dir" -type f -name '*Zone.Identifier' -delete
  fi

  total_deleted=$((total_deleted + count))
  echo "Deleted $count file(s) in: $dir"
done

echo "Total deleted: $total_deleted"