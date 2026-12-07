#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 BUILD_DIR" >&2
    exit 2
fi
mkdir -p "$1"
output=$(cd "$1" && pwd)
export CARGO_TARGET_DIR="$output/cargo"
export RK_NPU_MATMUL_ROOT="$repo/third_party/open_rknpu2_lm_infer/native/rk_npu_matmul"
cd "$repo/third_party/open_rknpu2_lm_infer"
if [ "$(uname -m)" = aarch64 ]; then
    cargo build --locked --release --no-default-features --features model-llama,model-qwen3 --example qwen3_asr
    binary="$CARGO_TARGET_DIR/release/examples/qwen3_asr"
else
    prefix=${CROSS_COMPILE:-aarch64-linux-gnu-}
    cc=$(command -v "${prefix}gcc")
    cxx=$(command -v "${prefix}g++")
    export CC_aarch64_unknown_linux_gnu="$cc"
    export CXX_aarch64_unknown_linux_gnu="$cxx"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$cc"
    if [ -z "${BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu:-}" ]; then
        sysroot=$("$cc" -print-sysroot)
        gcc_include=$("$cc" -print-file-name=include)
        if [ -f "$sysroot/usr/include/aarch64-linux-gnu/bits/libc-header-start.h" ]; then
            libc_flags="-isystem $sysroot/usr/include/aarch64-linux-gnu"
        elif [ -f /usr/aarch64-linux-gnu/include/bits/libc-header-start.h ]; then
            libc_flags="-isystem /usr/aarch64-linux-gnu/include"
        else
            libc_flags=""
        fi
        export BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu="--sysroot=$sysroot -isystem $gcc_include $libc_flags"
    fi
    cargo build --locked --release --target aarch64-unknown-linux-gnu \
        --no-default-features --features model-llama,model-qwen3 --example qwen3_asr
    binary="$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release/examples/qwen3_asr"
    mkdir -p "$output/lib"
    openmp=$("$cc" -print-file-name=libgomp.so.1)
    test -f "$openmp"
    install -m 755 "$openmp" "$output/lib/libgomp.so.1"
fi
install -m 755 "$binary" "$output/qwen3_asr"
