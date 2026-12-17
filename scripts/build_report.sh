#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-docx}" != docx || $# -gt 2 ]]; then
    echo "Usage: $0 [docx [output-path]]" >&2
    exit 2
fi
output="${2:-outputs/drafts/Project3-14-1.docx}"
mkdir -p "$(dirname "$output")"
pandoc report/[0-9][0-9]-*.md --resource-path=.:report --to=docx -o "$output"
