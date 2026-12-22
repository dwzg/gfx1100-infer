#!/usr/bin/env bash
# Formats the C++ sources with .clang-format (the shaders and the generated tables are left alone),
# files not yet added to git included.
#   scripts/format.sh          rewrite the files
#   scripts/format.sh --check  fail if a file is not formatted (what CI runs)
cd "$(dirname "$0")/.." || exit 1
files=$(git ls-files --cached --others --exclude-standard 'src/*.cpp' 'src/*.h' 'tests/*.cpp')
if [ "$1" = "--check" ]; then clang-format --dry-run --Werror $files; else clang-format -i $files; fi
