#!/usr/bin/env bash
set -eo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
: "${REPRO_DEPS:?set REPRO_DEPS to a dependency build directory}"
deps=$(realpath -m "$REPRO_DEPS")
mkdir -p "$deps"

# Apply the QLI fix in a local overlay. Leave the installed wheel intact.
installed=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("sgl_kernel_npu")
if spec is None or spec.origin is None:
    raise SystemExit("Install the matching sgl-kernel-npu wheel first.")
print(Path(spec.origin).resolve().parent)
PY
)
selector=implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
qli="$deps/qli/sgl_kernel_npu"
patched=264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb
stock=9f521cb2671de55306c9dba29676f40bf268c44c663617f9152697715ea098c7
mkdir -p "$deps/qli"
if ! printf '%s  %s\n' "$patched" "$qli/$selector" | sha256sum --check --status; then
    staged=$(mktemp "$deps/qli/selector.XXXXXX")
    trap 'rm -f -- "$staged"' EXIT
    if printf '%s  %s\n' "$patched" "$installed/$selector" | sha256sum --check --status; then
        cp "$installed/$selector" "$staged"
    else
        printf '%s  %s\n' "$stock" "$installed/$selector" | sha256sum --check
        patch --batch --output="$staged" "$installed/$selector" "$here/qli-dma-seed.patch"
    fi
    printf '%s  %s\n' "$patched" "$staged" | sha256sum --check
    [[ -e "$qli" ]] || cp -as "$installed" "$qli"
    mv -f -- "$staged" "$qli/$selector"
fi

vendor="$deps/deepgemm"
revision=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
if [[ ! -e "$vendor" ]]; then
    git init -q "$vendor"
    git -C "$vendor" fetch --depth 1 https://github.com/deepseek-ai/DeepGEMM-Ascend.git "$revision"
    git -C "$vendor" checkout -q --detach FETCH_HEAD
fi
[[ $(git -C "$vendor" rev-parse HEAD) == "$revision" ]] ||
    { echo "Expected DeepGEMM $revision in $vendor" >&2; exit 2; }
git -C "$vendor" submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
if ! git -C "$vendor" apply --reverse --check "$here/deepgemm-runtime.patch" 2>/dev/null; then
    git -C "$vendor" apply --check "$here/deepgemm-runtime.patch"
    git -C "$vendor" apply "$here/deepgemm-runtime.patch"
fi
cp "$here/deepjit-exception.hpp" "$vendor/third-party/deep-jit/include/deep_jit/utils/exception.hpp"

cd "$vendor"
sha256sum --quiet -c "$here/deepgemm.sha256"
sdk="$ASCEND_HOME_PATH/tools/hcc"
host_lib="$sdk/aarch64-target-linux-gnu/lib64"
export LD_LIBRARY_PATH="$host_lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -x "$sdk/bin/aarch64-target-linux-gnu-g++" && -z ${CXX:-} ]]; then
    export CC="$sdk/bin/aarch64-target-linux-gnu-gcc"
    export CXX="$sdk/bin/aarch64-target-linux-gnu-g++"
fi
"${CXX:-c++}" --version | head -n 1
printf '#include <format>\n' | "${CXX:-c++}" -std=c++20 -x c++ -fsyntax-only -
env -u CPATH -u CPLUS_INCLUDE_PATH DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 \
    MAX_JOBS="${MAX_JOBS:-2}" python3 setup.py build_ext --inplace
