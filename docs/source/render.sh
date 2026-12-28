#!/bin/bash
set -e
page="file://$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
run() { "$chrome" --headless --disable-gpu --hide-scrollbars --allow-file-access-from-files --user-data-dir="$profile" --virtual-time-budget=10000 "$@" "$page" 2>/dev/null; }
size=$(run --window-size=2400,2400 --dump-dom | sed -n 's/.*data-size="\([0-9]*,[0-9]*\)".*/\1/p' | head -1)
[ -n "$size" ] || { echo "The page did not finish drawing: $1" >&2; exit 1; }
run --window-size="$size" --force-device-scale-factor=2 --screenshot="$2"
echo "$2 ($size)"
