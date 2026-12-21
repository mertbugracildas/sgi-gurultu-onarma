#!/usr/bin/env bash
set -e
TMP=$(mktemp -d)
git clone --depth 1 --filter=blob:none --sparse https://github.com/cszn/DnCNN.git "$TMP/dncnn"
(cd "$TMP/dncnn" && git sparse-checkout set testsets/Set12 testsets/BSD68)
mkdir -p data
cp -r "$TMP/dncnn/testsets/Set12" "$TMP/dncnn/testsets/BSD68" data/
rm -rf "$TMP"
echo "Set12: $(ls data/Set12/*.png | wc -l) görüntü, BSD68: $(ls data/BSD68/*.png | wc -l) görüntü"
bash "$(dirname "$0")/kodak_indir.sh"
