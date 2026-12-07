#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=a8792016f31334b972b79617fee70f6262feb8e6
if [[ $# != 2 ]]; then
    echo 'Usage: bash prepare_source.sh common|peak-4k TARGET' >&2
    exit 2
fi
variant=$1
target=$2
case "$variant" in common|peak-4k) ;; *) echo "Unknown variant: $variant" >&2; exit 2;; esac
target=$(realpath -m "$target")
[[ ! -e "$target" ]] || { echo "Choose a fresh target: $target" >&2; exit 2; }
if ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
    printf 'Missing benchmark baseline %s. From the PR checkout, run:\n' "$base" >&2
    printf '  git fetch --depth 1 origin %s\n' "$base" >&2
    exit 2
fi
git -C "$repo" -c core.autocrlf=false worktree add --detach "$target" "$base"
trap 'printf "Source preparation failed. Inspect the new worktree at %s before retrying.\n" "$target" >&2' ERR
# git apply validates all hunks before writing. The manifest checks the final
# bytes, including the retained benchmark entry points.
git -C "$target" -c core.autocrlf=false apply "$here/common.patch"
if [[ $variant == peak-4k ]]; then
    git -C "$target" -c core.autocrlf=false apply "$here/peak-4k.patch"
fi
(cd "$target" && sha256sum --quiet -c "$here/$variant.sha256")
trap - ERR
printf 'Prepared %s at %s\n' "$variant" "$target"
