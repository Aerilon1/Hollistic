#!/usr/bin/env bash
# Run this copy's own tests (its lib tests, the docking ones among them, and
# tests/docking_workflows.rs) offline, from a scratch copy with its own target dir.
#
# Why a scratch copy: this folder's own workspace has no Cargo.lock, and resolving one offline
# needs crates the build machine never downloaded (fontique, dify, egui's serde feature). The copy
# drops those optional rows (`system_fonts`, `screen-testing`, the IME event fixtures that need
# egui's serde feature), takes EffectCraft's Cargo.lock as its seed, and gets the test fonts this
# copy leaves out (assets) from cargo's checkout of craft-libs at `REV`.
#
#   bash vendor/craft-ui/own-tests.sh [extra cargo test args, e.g. -- docking::]
#
# CARGO_BUILD_JOBS is honoured; KEEP=1 keeps the scratch target (deleted otherwise).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
# The copy's `path = "../<repo>/..."` rows name the other vendored folders (vendor/craft-libs,
# vendor/egui, vendor/winit): absolute in the scratch copy (`pwd -W`: a path cargo reads on Windows).
vendor=$(cd "$here/.." && { pwd -W 2>/dev/null || pwd; })
rev=$(tr -d '[:space:]' < "$here/REV")
checkout=""
for dir in "$HOME"/.cargo/git/checkouts/craft-libs-*/"${rev:0:7}"; do
    if [ -d "$dir/crates/ui/tests/fonts" ]; then checkout=$dir; fi
done
if [ -z "$checkout" ]; then
    echo "own-tests: no cargo checkout of craft-libs at ${rev:0:7} (build EffectCraft once first)" >&2
    exit 2
fi
work="${CRAFT_UI_TEST_DIR:-${TEMP:-/tmp}/craft-ui-own-tests}"
rm -rf "$work/craft-ui"
mkdir -p "$work"
cp -r "$here" "$work/craft-ui"
cp -r "$checkout/crates/ui/tests/fonts" "$checkout/crates/ui/tests/snapshots" "$work/craft-ui/tests/"
cd "$work/craft-ui"
sed -i -e '/^fontique = /d' -e '/^unicode-script = /d' -e 's/^system_fonts = .*/system_fonts = []/' \
    -e '/^egui_kittest = { version = "0.37", features = \["snapshot"/d' -e 's/^screen-testing = .*/screen-testing = []/' \
    -e 's/features = \["default_fonts", "serde"\] }/features = ["default_fonts"] }/' \
    -e 's/features = \["svg"\] }/}/' \
    -e 's/^egui_kittest = { version = "0.37", features = \["wgpu"\] }/egui_kittest = { version = "0.37", features = ["eframe", "wgpu"] }/' \
    -e '/^wasm-bindgen-test = /d' -e "s|path = \"\.\./|path = \"$vendor/|" Cargo.toml
sed -i 's/^mod tests;/#[cfg(any())]\nmod tests;/' src/ime/mod.rs
cp "$root/Cargo.lock" Cargo.lock
status=0
CARGO_TARGET_DIR="$work/target" CARGO_PROFILE_DEV_DEBUG=0 \
    cargo test --offline --no-fail-fast --lib --test docking_workflows --features testing,native-windows "$@" || status=$?
if [ "${KEEP:-0}" != "1" ]; then rm -rf "$work"; fi
exit $status
