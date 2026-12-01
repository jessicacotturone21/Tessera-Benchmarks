#!/usr/bin/env bash
#
# Fetches the scipy-openblas32 0.3.34.0.0 wheel from PyPI and unpacks it so
# that SCIPY_OPENBLAS_DIR (env.sh) exists. It is a binary distribution: nothing
# is built, and only python3 is needed (no pip). The wheel's sha256 is checked
# against the one PyPI lists. Does nothing if SCIPY_OPENBLAS_DIR is already
# there.
#
#   ./setup_scipy_openblas.sh
#   SCIPY_OPENBLAS_DIR=~/deps/scipy-openblas32-0.3.34.0.0/scipy_openblas32 ./setup_scipy_openblas.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
VERSION=0.3.34.0.0

if [[ -e $SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so ]]; then
  echo "scipy-openblas32 already in $SCIPY_OPENBLAS_DIR"
  exit 0
fi
[[ $(basename "$SCIPY_OPENBLAS_DIR") == scipy_openblas32 ]] || {
  echo "SCIPY_OPENBLAS_DIR must end in /scipy_openblas32 (the wheel unpacks there): $SCIPY_OPENBLAS_DIR" >&2
  exit 1
}
DEST="$(dirname "$SCIPY_OPENBLAS_DIR")"
mkdir -p "$DEST"

python3 -I - "$VERSION" "$(uname -m)" "$DEST" <<'PY'
import hashlib, io, json, sys, urllib.request, zipfile
version, arch, dest = sys.argv[1:]
with urllib.request.urlopen(f"https://pypi.org/pypi/scipy-openblas32/{version}/json") as r:
    files = json.load(r)["urls"]
# The manylinux wheel for this machine (not musllinux).
wheels = [f for f in files if f["filename"].endswith(".whl")
          and "manylinux" in f["filename"] and f["filename"].endswith(f"_{arch}.whl")]
if not wheels:
    sys.exit(f"no manylinux {arch} wheel of scipy-openblas32 {version} on PyPI")
w = wheels[0]
print(f"downloading {w['filename']}")
with urllib.request.urlopen(w["url"]) as r:
    data = r.read()
if hashlib.sha256(data).hexdigest() != w["digests"]["sha256"]:
    sys.exit(f"sha256 mismatch for {w['filename']}")
zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
PY

[[ -e $SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so ]] || {
  echo "unpacked, but $SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so is missing" >&2
  exit 1
}
echo "scipy-openblas32 $VERSION in $SCIPY_OPENBLAS_DIR"
