#!/bin/bash

set -e
set -o pipefail

# Verify the the working tree modifies no sql files relative to the main
# branch, except edits to migrations that list the previous sha1 in
# build.yaml (see ci/check_migration_edits.py). This will always pass on a
# deploy because the working tree is an unmodified copy of the main branch.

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

if [ -n "$modified" ]; then
    python3 "$(dirname "$0")/ci/check_migration_edits.py" "$target_treeish" $modified
fi
