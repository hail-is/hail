#!/bin/bash

set -e
set -o pipefail

# Verify the the working tree modifies no sql files relative to the main
# branch, except edits to migrations whose previous sha1 is listed under
# previousSha1s in build.yaml. This will always pass on a deploy because the
# working tree is an unmodified copy of the main branch.

target_treeish=${HAIL_TARGET_SHA:-$(git merge-base main HEAD)}

if [ ! -d sql ]; then
    echo 'No migrations to check, exiting.'
    exit 0
fi

changes=$(git diff --name-status --diff-filter=r $target_treeish sql \
    | grep -Ev $'^A|^M\t[^/]+/sql/estimated-current.sql|^D\t[^/]+/sql/delete-[^ ]+-tables.sql' \
    || true)

modified=$(grep $'^M\t' <<< "$changes" | cut -f2 || true)
others=$(grep -v $'^M\t' <<< "$changes" || true)

if [ -n "$others" ]; then
    echo "$others"
    echo 'At least one migration file was deleted or otherwise changed. See above.'
    exit 1
fi

build_yaml="$(dirname "$0")/build.yaml"
failed=0
for path in $modified; do
    # git diff prints repo-root-relative paths, which is what <tree>:<path> expects.
    old_sha1=$(git show "$target_treeish:$path" | sha1sum | cut -d ' ' -f1)
    if ! grep -q "$old_sha1" "$build_yaml"; then
        echo "$path: an applied migration was edited. Databases that ran it recorded sha1 $old_sha1: add it to previousSha1s for that migration in build.yaml."
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    exit 1
fi
