#!/usr/bin/env bash
# Export every diagrams/drawio/*.drawio to PNG (scale 2) and SVG with the
# draw.io desktop CLI. DRAWIO can point at any drawio binary.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
DRAWIO="${DRAWIO:-$HOME/tools/drawio/squashfs-root/drawio}"
mkdir -p "$here/png" "$here/svg"
for f in "${@:-$here/drawio/*.drawio}"; do
  for f2 in $f; do
    b="$(basename "$f2" .drawio)"
    "$DRAWIO" -x -f png --scale 2 --border 16 -o "$here/png/$b.png" "$f2" 2>&1 | grep -v -i dbus || true
    "$DRAWIO" -x -f svg --border 16 -o "$here/svg/$b.svg" "$f2" 2>&1 | grep -v -i dbus || true
  done
done
