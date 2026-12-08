#!/usr/bin/env bash
# Writes the FAILED and ERROR lines of a pytest log as the step output
# "failed", capped at 30 lines. Usage: failed_tests.sh LOG >> "$GITHUB_OUTPUT"
failed=$(grep -E '^(FAILED|ERROR) ' "$1" 2>/dev/null | sed -E 's/ - .*$//' || true)
count=$(printf '%s' "$failed" | grep -c . || true)
echo "failed<<EOF_FAILED"
printf '%s\n' "$failed" | head -n 30
if [ "$count" -gt 30 ]; then echo "... and $((count - 30)) more"; fi
echo "EOF_FAILED"
