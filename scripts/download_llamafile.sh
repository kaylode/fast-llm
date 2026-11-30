#!/usr/bin/env bash
# Install the llamafile 0.9.3 release used by both competition rounds
# (llamafile, llamafile-convert, llamafile-quantize, ...) into $LLAMAFILE_HOME.
set -euo pipefail

VERSION=0.9.3
CACHE="${FASTLLM_CACHE_DIR:-$HOME/.cache/fastllm}"
DEST="${LLAMAFILE_HOME:-$CACHE/llamafile-$VERSION}"

if [ -x "$DEST/bin/llamafile-convert" ]; then
  echo "llamafile $VERSION already installed in $DEST"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
url="https://github.com/mozilla-ai/llamafile/releases/download/$VERSION/llamafile-$VERSION.zip"
echo "Downloading $url"
if command -v curl >/dev/null 2>&1; then
  curl -fL --retry 3 -o "$tmp/llamafile.zip" "$url"
else  # e.g. slim container images
  python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$url" "$tmp/llamafile.zip"
fi
python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$tmp/llamafile.zip" "$tmp"
mkdir -p "$(dirname "$DEST")"
rm -rf "$DEST"
mv "$tmp/llamafile-$VERSION" "$DEST"
chmod +x "$DEST"/bin/*
echo "Installed to $DEST (set LLAMAFILE_HOME to use another location)"
