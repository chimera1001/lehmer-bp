#!/bin/sh
# get_instances.sh — download the BPPLIB instances of the paper (Delorme, Iori and Martello, "BPPLIB: a library for bin packing and
# cutting stock problems", Optimization Letters 12 (2018) 235-250) and verify every file against scripts/instances.sha256.
#
#   scripts/get_instances.sh [--dest DIR] [--from DIR]
#
#   --dest DIR   where to install (default: instances/ of this repository); the files land in DIR/BPP_Benchmarks/<folder>/<name>.txt with
#                BPPLIB's folder names (ANI_AI_CSP/AI, Falkenauer_CSP/Falkenauer_T, ..., "Irnich CSP"), the layout lbp and the tests expect
#   --from DIR   copy from a local BPPLIB tree instead of downloading (DIR holds the folders above, or DIR/BPP_Benchmarks does)
#
# Downloads the eight CSP-format archives from the BPPLIB page (curl or wget) and extracts them with bsdtar, unrar or 7z (RAR archives).
# Exit status 0 only if all 6 195 files are present and match their SHA-256.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
DEST="$HERE/../instances"
FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dest) DEST=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "get_instances.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
SUMS="$HERE/instances.sha256"
BASE="https://site.unibo.it/operations-research/en/research/bpplib-a-bin-packing-problem-library"
# archive URL path, archive file name, the top folder of its instances
ARCHIVES="falkenauer_csp.rar|Falkenauer_CSP.rar|Falkenauer_CSP
scholl_csp.rar|Scholl_CSP.rar|Scholl_CSP
waescher_csp.rar|Waescher_CSP.rar|Waescher_CSP
schwerin_csp.rar|Schwerin_CSP.rar|Schwerin_CSP
hard28_csp.rar|Hard28_CSP.rar|Hard28_CSP
randomly_generated_csp.rar|Randomly_Generated_CSP.rar|Randomly_Generated_CSP
ani_ai_csp.rar|ANI_AI_CSP.rar|ANI_AI_CSP
irnich-csp.rar|Irnich%20CSP.rar|Irnich CSP"

if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"; else SHA="shasum -a 256"; fi
mkdir -p "$DEST/BPP_Benchmarks"
OUT=$(cd "$DEST/BPP_Benchmarks" && pwd)

if [ -n "$FROM" ]; then
  SRC=$FROM
  [ -d "$FROM/BPP_Benchmarks" ] && SRC="$FROM/BPP_Benchmarks"
  echo "copying the instances from $SRC"
  cut -c67- "$SUMS" | while IFS= read -r f; do
    mkdir -p "$OUT/$(dirname "$f")"
    cp "$SRC/$f" "$OUT/$f"
  done
else
  if command -v curl >/dev/null 2>&1; then GET="curl -fL --retry 3 -o"; else GET="wget -O"; fi
  if command -v bsdtar >/dev/null 2>&1; then X="bsdtar"; elif command -v unrar >/dev/null 2>&1; then X="unrar"; elif command -v 7z >/dev/null 2>&1; then X="7z";
  else echo "get_instances.sh: needs bsdtar, unrar or 7z to extract the RAR archives" >&2; exit 2; fi
  WORK="$DEST/.download"
  mkdir -p "$WORK"
  printf '%s\n' "$ARCHIVES" | while IFS='|' read -r path file top; do
    local_name=$(printf '%s' "$file" | sed 's/%20/ /g')
    echo "downloading $local_name"
    $GET "$WORK/$local_name" "$BASE/$path/@@download/file/$file"
    rm -rf "$WORK/x" && mkdir -p "$WORK/x"
    case $X in
      bsdtar) bsdtar -xf "$WORK/$local_name" -C "$WORK/x" ;;
      unrar) unrar x -inul -o+ "$WORK/$local_name" "$WORK/x/" ;;
      7z) 7z x -y -bd "-o$WORK/x" "$WORK/$local_name" >/dev/null ;;
    esac
    # place every expected file of this archive by its name (instance names are unique in BPPLIB)
    grep -F "  $top/" "$SUMS" | cut -c67- | while IFS= read -r f; do
      src=$(find "$WORK/x" -type f -name "$(basename "$f")" | head -n 1)
      if [ -z "$src" ]; then echo "get_instances.sh: $f not found in $local_name" >&2; exit 3; fi
      mkdir -p "$OUT/$(dirname "$f")"
      cp "$src" "$OUT/$f"
    done
  done
  rm -rf "$WORK"
fi

echo "verifying $(wc -l < "$SUMS") files"
(cd "$OUT" && $SHA -c --quiet "$SUMS") || { echo "get_instances.sh: checksum mismatch (see above)" >&2; exit 4; }
echo "all instances present and verified in $OUT"
