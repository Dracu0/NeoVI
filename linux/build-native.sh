#!/usr/bin/env bash
# Build the opt-in Tauri candidate from the same clean commit as the portable CLI.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Use native x86-64 Linux.' >&2; exit 1; }
commit=$(git rev-parse HEAD)
[[ -z $(git status --porcelain --untracked-files=all) ]] || { echo 'Use a clean checkout.' >&2; exit 1; }
id=${NEOVI_BUILD_ID:-${commit:0:12}-$(date -u +%Y%m%d%H%M%S)}
[[ $id =~ ^${commit:0:12}-[0-9]{14}$ ]] || { echo 'Build ID does not match the checkout.' >&2; exit 1; }
export NEOVI_BUILD_ID="$id" NEOVI_SOURCE_COMMIT="$commit"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/launcher/src-tauri/target}"
if [[ ${NEOVI_SKIP_FRONTEND_BUILD:-0} == 1 ]]; then
    [[ -s launcher/dist/index.html ]] || { echo 'Missing launcher/dist/index.html.' >&2; exit 1; }
else
    pnpm --dir launcher install --frozen-lockfile
    pnpm --dir launcher build
fi
cargo build --release --locked --manifest-path launcher/src-tauri/Cargo.toml
native=$CARGO_TARGET_DIR/release/neovi-launcher
[[ -f $native && ! -L $native && -x $native ]] || { echo 'Missing native executable.' >&2; exit 1; }
[[ $(git rev-parse HEAD) == "$commit" && -z $(git status --porcelain --untracked-files=all) ]] ||
    { echo 'The checkout changed during the build.' >&2; exit 1; }
hash=$(sha256sum < "$native")
printf 'BuildId=%s\nLinuxLauncher=%s\nLinuxLauncherSha256=%s\n' "$id" "$native" "${hash%% *}"
