#!/bin/sh
# Fetch HyperHDG (with its submodules) at the commit used for the results in results/.
# In a git repository, prefer:  git submodule add https://github.com/HyperHDG/HyperHDG external/HyperHDG
set -e
COMMIT=4112ebdb52931d55136f514a1acc96a7620c8b93
DIR="$(cd "$(dirname "$0")/.." && pwd)/external/HyperHDG"
if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/HyperHDG/HyperHDG.git "$DIR"
fi
git -C "$DIR" fetch --quiet origin "$COMMIT" || true
git -C "$DIR" checkout --quiet "$COMMIT"
git -C "$DIR" submodule update --init --recursive
echo "HyperHDG at $(git -C "$DIR" rev-parse --short HEAD)"
