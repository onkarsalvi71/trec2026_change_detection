#!/usr/bin/env bash
# Downloads a local Temurin JDK (no sudo/brew required) for PyTerrier's JVM.
# PyTerrier (via pyjnius) needs a real JVM on the dlopen path; macOS ships none by default.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JDK_DIR="$REPO_ROOT/.jdk"

if find "$JDK_DIR" -maxdepth 1 -type d -name 'jdk-*' 2>/dev/null | grep -q .; then
    echo "JDK already present in $JDK_DIR"
    exit 0
fi

mkdir -p "$JDK_DIR"
ARCH="$(uname -m)"
case "$ARCH" in
    arm64) JDK_ARCH=aarch64 ;;
    x86_64) JDK_ARCH=x64 ;;
    *) echo "Unsupported arch: $ARCH" >&2; exit 1 ;;
esac

echo "Downloading Temurin 21 JDK for mac/$JDK_ARCH..."
curl -sL -o "$JDK_DIR/temurin.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/21/ga/mac/${JDK_ARCH}/jdk/hotspot/normal/eclipse?project=jdk"
tar xzf "$JDK_DIR/temurin.tar.gz" -C "$JDK_DIR"
rm "$JDK_DIR/temurin.tar.gz"
echo "JDK installed under $JDK_DIR"
