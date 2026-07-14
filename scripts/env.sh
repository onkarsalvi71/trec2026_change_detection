#!/usr/bin/env bash
# Source this before running the server or client scripts:
#   source scripts/env.sh
# Works when sourced from either bash or zsh.
if [ -n "${ZSH_VERSION:-}" ]; then
    SCRIPT_PATH="${(%):-%N}"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"

JDK_HOME="$(find "$REPO_ROOT/.jdk" -maxdepth 1 -type d -name 'jdk-*' 2>/dev/null | head -1)"
if [ -n "$JDK_HOME" ]; then
    export JAVA_HOME="$JDK_HOME/Contents/Home"
fi
