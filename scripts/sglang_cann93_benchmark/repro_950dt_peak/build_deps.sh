#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
: "${REPRO_DEPS:?set REPRO_DEPS to a dependency build directory}"
deps=$(realpath -m -- "$REPRO_DEPS")
mkdir -p "$deps"

# Apply the QLI fix in a local overlay. Leave the installed wheel intact.
prepare_qli() (
    if (cd "$deps" && sha256sum --check --status "$here/qli.sha256"); then
        return
    fi
    if [[ -e "$deps/qli" || -L "$deps/qli" ]]; then
        echo "Existing QLI overlay in $deps does not match the reference. Use a fresh REPRO_DEPS." >&2
        exit 2
    fi

    installed=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("sgl_kernel_npu")
if spec is None or spec.origin is None:
    raise SystemExit("Install the matching sgl-kernel-npu wheel first.")
print(Path(spec.origin).resolve().parent)
PY
    )
    # Stage the whole overlay first, so a failed patch cannot leave behind
    # a half-prepared qli/ tree. Files other than the selector stay symlinked.
    staging=$(mktemp -d "$deps/qli-stage.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    selector=sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
    stock=9f521cb2671de55306c9dba29676f40bf268c44c663617f9152697715ea098c7
    mkdir -p "$staging/qli"
    cp -as -- "$installed" "$staging/qli/sgl_kernel_npu"
    staged=$(mktemp "$staging/selector.XXXXXX")
    if ! (cd "$staging" && sha256sum --check --status "$here/qli.sha256"); then
        original="$installed/${selector#sgl_kernel_npu/}"
        printf '%s  %s\n' "$stock" "$original" | sha256sum --check ||
            { echo 'QLI selector bytes differ from the supported sgl-kernel-npu build.' >&2; exit 2; }
        patch --batch --forward --output="$staged" "$original" "$here/qli-dma-seed.patch"
        mv -f -- "$staged" "$staging/qli/$selector"
    fi
    (cd "$staging" && sha256sum --check "$here/qli.sha256")
    mv -T -- "$staging/qli" "$deps/qli"
)

prepare_qli

vendor="$deps/deepgemm"
revision=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
if [[ ! -e "$vendor" ]]; then
    git init -q "$vendor"
fi
[[ -d "$vendor/.git" ]] ||
    { echo "Expected a dedicated DeepGEMM checkout in $vendor." >&2; exit 2; }
# Retry a failed fetch in the same dependency directory.
if ! git -C "$vendor" rev-parse --verify HEAD >/dev/null 2>&1; then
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
jit_header="$vendor/third-party/deep-jit/include/deep_jit/utils/exception.hpp"
# Keep the mtime on reruns so an unchanged header doesn't rebuild the host extension.
if ! cmp -s "$here/deepjit-exception.hpp" "$jit_header"; then
    cp -- "$here/deepjit-exception.hpp" "$jit_header"
fi

cd "$vendor"
sha256sum --quiet -c "$here/deepgemm.sha256"
sdk="$ASCEND_HOME_PATH/tools/hcc"
host_lib="$sdk/aarch64-target-linux-gnu/lib64"
export LD_LIBRARY_PATH="$host_lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -x "$sdk/bin/aarch64-target-linux-gnu-g++" && -z ${CXX:-} ]]; then
    export CC="$sdk/bin/aarch64-target-linux-gnu-gcc"
    export CXX="$sdk/bin/aarch64-target-linux-gnu-g++"
fi
"${CXX:-c++}" --version | sed -n '1p'
if ! printf '#include <format>\n' | env -u CPATH -u CPLUS_INCLUDE_PATH "${CXX:-c++}" -std=c++20 -x c++ -fsyntax-only -; then
    echo 'DeepGEMM host build requires a C++20 compiler with <format>. Set CC and CXX or use the CANN SDK compiler.' >&2
    exit 2
fi
env -u CPATH -u CPLUS_INCLUDE_PATH DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 \
    MAX_JOBS="${MAX_JOBS:-2}" python3 setup.py build_ext --inplace
