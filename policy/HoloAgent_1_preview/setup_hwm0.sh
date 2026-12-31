#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
target="$root/policy/HWM0"
revision=05176a54c2b9118090f78fb466a1f22e18a12fb6
check() { python3 "$here/check_hwm0.py" "$1"; }

case "$#:${1:-}" in
    1:--check) check "$target"; exit 0 ;;
    0:|2:--from) ;;
    *) echo 'Usage: bash setup_hwm0.sh [--check | --from LOCAL_HWM0_DIR]' >&2; exit 2 ;;
esac
if [[ -e $target || -L $target ]]; then
    echo 'Using existing policy/HWM0 without modifying it.'
    check "$target"
    exit 0
fi

caller=$PWD
cd "$root"
if [[ $(git rev-parse --show-toplevel) != "$root" ]] || git ls-files --error-unmatch policy/HWM0 >/dev/null 2>&1; then
    echo 'Expected an XPolicyLab checkout without tracked HWM0 files. Restore tracked files with Git.' >&2
    exit 1
fi
stage=$(mktemp -d "$root/policy/.hra-install.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/HWM0"
if [[ $# == 2 ]]; then
    source_dir=$(cd "$caller" && cd -- "$2" && pwd -P)
    GIT_NO_LAZY_FETCH=1 git ls-tree -r "$revision:policy/HWM0" > "$stage/manifest"
    while read -r mode type hash path; do
        if [[ $type != blob || $(git hash-object --no-filters "$source_dir/$path") != "$hash" ]]; then
            echo "Missing or modified HWM0 file: $path" >&2
            exit 1
        fi
        install -D -m "${mode: -3}" "$source_dir/$path" "$stage/HWM0/$path"
    done < "$stage/manifest"
else
    if ! GIT_NO_LAZY_FETCH=1 git archive "$revision:policy/HWM0" > "$stage/source.tar" 2>/dev/null; then
        git init -q --bare "$stage/upstream.git"
        git -C "$stage/upstream.git" remote add origin https://github.com/XPolicyLab/XPolicyLab.git
        git -C "$stage/upstream.git" fetch --depth=1 --filter=blob:none --no-tags origin "$revision"
        git -C "$stage/upstream.git" archive "$revision:policy/HWM0" > "$stage/source.tar"
    fi
    tar -xf "$stage/source.tar" -C "$stage/HWM0"
fi
check "$stage/HWM0"
exclude=$(git rev-parse --git-path info/exclude)
mkdir -p "$(dirname "$exclude")"
if ! grep -Fxq '/policy/HWM0/' "$exclude" 2>/dev/null; then
    printf '\n/policy/HWM0/\n' >> "$exclude"
fi
mv -Tn "$stage/HWM0" "$target"
[[ ! -d $stage/HWM0 ]] || { echo 'HWM0 appeared during setup; refusing to overwrite.' >&2; exit 1; }
echo "Installed policy/HWM0 from $revision (locally excluded from Git)."
