#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
revision=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
strict=${REPRO_STRICT:-0}
skip_qli=${REPRO_SKIP_QLI_PATCH:-0}
rebuild_deepgemm=${REPRO_REBUILD_DEEPGEMM:-0}
fetch_only=0
archive_out=""

usage() {
    cat <<'EOF'
Usage:
  bash build_deps.sh                                 # Prepare QLI overlay + build DeepGEMM on target machine
  bash build_deps.sh --fetch-only [OUTPUT_TAR_GZ]    # On an internet-connected PC: fetch & patch DeepGEMM into a tarball for offline upload

Key environment variables:
  REPRO_DEPS             Directory for QLI overlay and DeepGEMM checkout/build (required)
  ASCEND_HOME_PATH       CANN 9.3 root from `source set_env.sh` (required unless --fetch-only)
  DEEPGEMM_SRC           Optional offline path (directory or .tar.gz/.tgz/.tar) uploaded from a local PC
  DEEPGEMM_GIT_REMOTE    Optional mirror URL for DeepGEMM-Ascend
  REPRO_STRICT=1         Enforce exact reference SHA-256 hashes (default 0: warn on non-reference builds)
  REPRO_SKIP_QLI_PATCH=1 Skip creating the QLI overlay (use installed sgl-kernel-npu directly)
  REPRO_REBUILD_DEEPGEMM=1 Force rebuilding DeepGEMM host extension even if already importable
EOF
}

while (( $# )); do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --fetch-only)
            fetch_only=1
            shift
            if (( $# )) && [[ "$1" != --* ]]; then
                archive_out="$1"
                shift
            fi
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

warn_or_fail() {
    if [[ "$strict" == "1" ]]; then
        echo "ERROR (REPRO_STRICT=1): $*" >&2
        exit 2
    fi
    echo "WARNING: $*" >&2
}

: "${REPRO_DEPS:?set REPRO_DEPS to a dependency build directory}"
mkdir -p "$REPRO_DEPS"
deps=$(cd "$REPRO_DEPS" && pwd)

check_sha256() {
    local dir=$1
    local manifest=$2
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$dir" && sha256sum --quiet -c "$manifest" >/dev/null 2>&1)
    elif command -v shasum >/dev/null 2>&1; then
        (cd "$dir" && shasum -a 256 -s -c "$manifest" >/dev/null 2>&1)
    else
        return 1
    fi
}

if (( ! fetch_only )); then
    : "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
fi

# Apply the QLI DMA seed fix in a local symlink overlay without modifying the installed wheel.
prepare_qli() (
    if [[ "$skip_qli" == "1" ]]; then
        echo "Skipping QLI overlay because REPRO_SKIP_QLI_PATCH=1."
        return
    fi
    selector=sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
    stock=9f521cb2671de55306c9dba29676f40bf268c44c663617f9152697715ea098c7

    if check_sha256 "$deps" "$here/qli.sha256"; then
        return
    fi
    if [[ -r "$deps/qli/$selector" ]] &&
        patch --batch --reverse --dry-run --silent "$deps/qli/$selector" "$here/qli-dma-seed.patch" >/dev/null 2>&1; then
        warn_or_fail "Existing QLI overlay in $deps/qli is patched but its hash differs from reference 2026.11.0.post4; reusing it."
        return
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
    original="$installed/${selector#sgl_kernel_npu/}"
    if [[ ! -r "$original" ]]; then
        warn_or_fail "Cannot find $original in installed sgl-kernel-npu; skipping QLI overlay."
        return
    fi

    if patch --batch --reverse --dry-run --silent "$original" "$here/qli-dma-seed.patch" >/dev/null 2>&1; then
        echo "Installed sgl-kernel-npu already contains the QLI DMA seed fix; skipping QLI overlay."
        return
    fi

    if [[ -e "$deps/qli" || -L "$deps/qli" ]]; then
        warn_or_fail "Refreshing stale QLI overlay in $deps/qli."
    fi

    # Stage the whole overlay first so a failed patch cannot leave behind a half-prepared tree.
    staging=$(mktemp -d "$deps/qli-stage.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    mkdir -p "$staging/qli"
    cp -as -- "$installed" "$staging/qli/sgl_kernel_npu"
    staged=$(mktemp "$staging/selector.XXXXXX")

    if printf '%s  %s\n' "$stock" "$original" | sha256sum --check --status 2>/dev/null; then
        patch --batch --forward --output="$staged" "$original" "$here/qli-dma-seed.patch"
        mv -f -- "$staged" "$staging/qli/$selector"
        (cd "$staging" && sha256sum --check "$here/qli.sha256")
    else
        warn_or_fail "Installed sgl-kernel-npu QLI selector differs from reference 2026.11.0.post4."
        if patch --batch --forward --dry-run --silent "$original" "$here/qli-dma-seed.patch" >/dev/null 2>&1; then
            patch --batch --forward --output="$staged" "$original" "$here/qli-dma-seed.patch"
            mv -f -- "$staged" "$staging/qli/$selector"
            echo "Applied qli-dma-seed.patch cleanly onto non-reference sgl-kernel-npu."
        else
            warn_or_fail "qli-dma-seed.patch could not be applied to $original; continuing with installed sgl-kernel-npu unmodified."
            return
        fi
    fi

    rm -rf -- "$deps/qli"
    mv -T -- "$staging/qli" "$deps/qli"
)

unpack_deepgemm_src() (
    local src=$1
    local dst=$2
    local tmp
    tmp=$(mktemp -d "$deps/deepgemm-unpack.XXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT

    if [[ -d "$src" ]]; then
        cp -a -- "$src/." "$tmp/"
    elif [[ -f "$src" ]]; then
        case "$src" in
            *.tar.gz|*.tgz) tar -xzf "$src" -C "$tmp" ;;
            *.tar) tar -xf "$src" -C "$tmp" ;;
            *)
                echo "Unsupported DEEPGEMM_SRC archive '$src'. Provide a directory or .tar.gz/.tgz/.tar." >&2
                exit 2
                ;;
        esac
    else
        echo "DEEPGEMM_SRC '$src' does not exist." >&2
        exit 2
    fi

    local root="$tmp"
    if [[ ! -f "$root/setup.py" && ! -d "$root/deep_gemm" ]]; then
        local entries=("$tmp"/*)
        if (( ${#entries[@]} == 1 )) && [[ -d "${entries[0]}" ]]; then
            root="${entries[0]}"
        fi
    fi
    if [[ ! -f "$root/setup.py" && ! -d "$root/deep_gemm" ]]; then
        echo "DEEPGEMM_SRC '$src' does not look like a DeepGEMM-Ascend tree (missing setup.py/deep_gemm)." >&2
        exit 2
    fi
    mv -- "$root" "$dst"
)

prepare_deepgemm_source() {
    local vendor="$deps/deepgemm"
    local remote="${DEEPGEMM_GIT_REMOTE:-https://github.com/deepseek-ai/DeepGEMM-Ascend.git}"

    if [[ ! -e "$vendor" && -n "${DEEPGEMM_SRC:-}" ]]; then
        echo "Staging DeepGEMM-Ascend offline source from $DEEPGEMM_SRC ..."
        unpack_deepgemm_src "$DEEPGEMM_SRC" "$vendor"
    fi

    if [[ ! -e "$vendor" ]]; then
        mkdir -p "$vendor"
        git init -q "$vendor"
    fi

    if [[ ! -f "$vendor/setup.py" && ! -d "$vendor/deep_gemm" ]]; then
        if [[ ! -d "$vendor/.git" ]]; then
            echo "Directory $vendor exists but is neither a DeepGEMM source tree nor a git checkout." >&2
            exit 2
        fi
        if ! git -C "$vendor" rev-parse --verify HEAD >/dev/null 2>&1; then
            echo "Fetching DeepGEMM-Ascend ($revision) from $remote ..."
            if ! git -C "$vendor" fetch --depth 1 "$remote" "$revision"; then
                cat >&2 <<EOF
ERROR: Failed to fetch DeepGEMM-Ascend from $remote.
If this machine has no GitHub access, prepare the offline source tarball on your local PC:
  REPRO_DEPS=/tmp/repro-deps bash "$here/build_deps.sh" --fetch-only /tmp/deepgemm-pr138-src.tar.gz
Upload /tmp/deepgemm-pr138-src.tar.gz to this machine, then run:
  DEEPGEMM_SRC=/path/to/deepgemm-pr138-src.tar.gz bash "$here/build_deps.sh"
EOF
                exit 2
            fi
            git -C "$vendor" checkout -q --detach FETCH_HEAD
        fi
    fi

    if [[ -d "$vendor/.git" ]] && git -C "$vendor" rev-parse --verify HEAD >/dev/null 2>&1; then
        local current_rev
        current_rev=$(git -C "$vendor" rev-parse HEAD)
        if [[ "$current_rev" != "$revision" ]]; then
            warn_or_fail "DeepGEMM checkout in $vendor is $current_rev (reference is $revision)."
        fi
    fi

    local deep_jit_dir="$vendor/third-party/deep-jit/include/deep_jit"
    local magic_enum_dir="$vendor/third-party/magic_enum/include"
    if [[ ! -d "$deep_jit_dir" || ! -d "$magic_enum_dir" ]]; then
        if [[ -d "$vendor/.git" ]]; then
            echo "Initializing DeepGEMM submodules (deep-jit, magic_enum) ..."
            if ! git -C "$vendor" submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum; then
                cat >&2 <<EOF
ERROR: Failed to fetch DeepGEMM submodules (third-party/deep-jit, third-party/magic_enum).
For offline machines, run --fetch-only on an internet-connected PC and upload the tarball via DEEPGEMM_SRC.
EOF
                exit 2
            fi
        else
            echo "ERROR: Missing third-party/deep-jit or third-party/magic_enum under $vendor (and no .git to fetch them)." >&2
            echo "Prepare the full bundle with 'bash build_deps.sh --fetch-only' on an internet-connected PC and upload it." >&2
            exit 2
        fi
    fi

    # Apply deepgemm-runtime.patch without requiring .git (works on Linux, macOS, and Git Bash).
    if (cd "$vendor" && git apply --reverse --check "$here/deepgemm-runtime.patch" >/dev/null 2>&1); then
        : # already applied
    elif (cd "$vendor" && git apply --check "$here/deepgemm-runtime.patch" >/dev/null 2>&1); then
        (cd "$vendor" && git apply "$here/deepgemm-runtime.patch")
    elif command -v patch >/dev/null 2>&1 && (cd "$vendor" && patch -p1 --batch --reverse --dry-run --silent <"$here/deepgemm-runtime.patch" >/dev/null 2>&1); then
        : # already applied
    elif command -v patch >/dev/null 2>&1 && (cd "$vendor" && patch -p1 --batch --forward --dry-run --silent <"$here/deepgemm-runtime.patch" >/dev/null 2>&1); then
        (cd "$vendor" && patch -p1 --batch --forward <"$here/deepgemm-runtime.patch")
    elif grep -q "shared_routed_post_scale" "$vendor/deep_gemm/mega/inference.py" 2>/dev/null &&
         grep -q "shared_routed_post_scale" "$vendor/csrc/apis/mega_moe.hpp" 2>/dev/null; then
        warn_or_fail "deepgemm-runtime.patch did not match cleanly, but shared_routed_post_scale is already present in $vendor."
    else
        echo "ERROR: Could not apply deepgemm-runtime.patch to $vendor and required shared_routed_post_scale symbols are absent." >&2
        exit 2
    fi

    local jit_header="$vendor/third-party/deep-jit/include/deep_jit/utils/exception.hpp"
    # Keep mtime on reruns so an unchanged header does not rebuild the host extension.
    if [[ ! -r "$jit_header" ]] || ! cmp -s "$here/deepjit-exception.hpp" "$jit_header"; then
        mkdir -p "$(dirname "$jit_header")"
        cp -- "$here/deepjit-exception.hpp" "$jit_header"
    fi

    if ! check_sha256 "$vendor" "$here/deepgemm.sha256"; then
        warn_or_fail "DeepGEMM source files in $vendor differ from deepgemm.sha256."
    fi
}

if (( ! fetch_only )); then
    prepare_qli
fi

prepare_deepgemm_source
vendor="$deps/deepgemm"

if (( fetch_only )); then
    archive="${archive_out:-$deps/deepgemm-pr138-src.tar.gz}"
    mkdir -p "$(dirname "$archive")"
    tar -czf "$archive" --exclude='.git' -C "$deps" deepgemm
    cat <<EOF
Offline DeepGEMM source bundle created:
  $archive

Upload it to your intranet Ascend 950DT machine, then run:
  export REPRO_DEPS="\$HOME/.cache/sglang-prefill-950dt/deps"
  export DEEPGEMM_SRC="/path/to/$(basename "$archive")"
  bash "\$KIT/build_deps.sh"
EOF
    exit 0
fi

sdk="$ASCEND_HOME_PATH/tools/hcc"
host_lib="$sdk/aarch64-target-linux-gnu/lib64"
export LD_LIBRARY_PATH="$host_lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Skip compiler probe and rebuild if a compatible DeepGEMM host extension is already built in $vendor.
if [[ "$rebuild_deepgemm" != "1" ]] && VENDOR_DIR="$vendor" PYTHONPATH="$vendor${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY' >/dev/null 2>&1
from inspect import signature
from pathlib import Path
import os
import deep_gemm

root = Path(os.environ["VENDOR_DIR"]).resolve()
assert Path(deep_gemm.__file__).resolve().is_relative_to(root)
api = deep_gemm.fp8_fp4_mega_moe
native = deep_gemm._C.fp8_fp4_mega_moe
params = signature(api).parameters
for name in ("shared_input", "shared_routed_post_scale"):
    assert name in params
    assert name in (native.__doc__ or "")
PY
then
    echo "DeepGEMM host extension in $vendor is already built and compatible (set REPRO_REBUILD_DEEPGEMM=1 to rebuild)."
    exit 0
fi

cd "$vendor"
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
