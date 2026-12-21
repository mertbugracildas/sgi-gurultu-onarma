#!/usr/bin/env bash
set -e
TMP=$(mktemp -d)
git clone --depth 1 --filter=blob:none --sparse https://github.com/cszn/FFDNet.git "$TMP/ffdnet"
(cd "$TMP/ffdnet" && git sparse-checkout set testsets/Kodak24)
mkdir -p data
cp -r "$TMP/ffdnet/testsets/Kodak24" data/
rm -rf "$TMP"
echo "Kodak24: $(ls data/Kodak24/*.png | wc -l) görüntü"
