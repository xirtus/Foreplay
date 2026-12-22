#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Builds extra.img (gzip newc cpio) for /x17vk/ on the stick: /x17init plus optional kernel
# modules for the oracle kernel in /x17mods (pass .ko files as arguments).
set -e
D=$(mktemp -d); here=$(cd "$(dirname "$0")" && pwd)
cp "$here/extra/x17init" "$D/x17init"; chmod 755 "$D/x17init"
mkdir -p "$D/x17mods"; for k in "$@"; do cp "$k" "$D/x17mods/"; done
(cd "$D" && find . | LC_ALL=C sort | cpio -o -H newc --owner 0:0 --quiet | gzip -9) > "${OUT:-extra.img}"
rm -rf "$D"; ls -l "${OUT:-extra.img}"
