#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=a8792016f31334b972b79617fee70f6262feb8e6
variant=${1:?Usage: bash prepare_source.sh common|peak-4k ABSOLUTE_TARGET}
target=${2:?Set a fresh target path for the prepared checkout}
case "$variant" in common|peak-4k) ;; *) echo "Unknown variant: $variant" >&2; exit 2;; esac
target=$(realpath -m "$target")
[[ ! -e "$target" ]] || { echo "Choose a fresh target: $target" >&2; exit 2; }
git -C "$repo" cat-file -e "$base^{commit}"
git -C "$repo" -c core.autocrlf=false worktree add --detach "$target" "$base"
git -C "$target" -c core.autocrlf=false apply --check "$here/common.patch"
git -C "$target" -c core.autocrlf=false apply "$here/common.patch"
if [[ $variant == peak-4k ]]; then
    git -C "$target" -c core.autocrlf=false apply --check "$here/peak-4k.patch"
    git -C "$target" -c core.autocrlf=false apply "$here/peak-4k.patch"
fi
(cd "$target" && sha256sum --quiet -c "$here/$variant.sha256")
printf 'Prepared %s at %s\n' "$variant" "$target"
