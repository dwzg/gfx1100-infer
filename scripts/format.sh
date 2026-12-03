#!/usr/bin/env bash
# Formats the C++ sources with .clang-format (the shaders and the generated tables are left alone).
#   scripts/format.sh          rewrite the files
#   scripts/format.sh --check  fail if a file is not formatted (what CI runs)
cd "$(dirname "$0")/.." || exit 1
files=$(git ls-files 'src/*.cpp' 'src/*.h' 'tests/*.cpp')
if [ "$1" = "--check" ]; then clang-format --dry-run --Werror $files; else clang-format -i $files; fi
