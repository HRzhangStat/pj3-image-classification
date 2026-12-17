#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
format="${1:-pdf}"
case "$format" in
    docx|pdf) ;;
    *) echo "Usage: $0 [pdf|docx] [output-path]" >&2; exit 2 ;;
esac
output="${2:-outputs/drafts/Project3-14-1.$format}"
mkdir -p "$(dirname "$output")"
if [[ "$format" == docx ]]; then
    pandoc report/[0-9][0-9]-*.md --resource-path=.:report -o "$output"
else
    temporary="$(mktemp -d)"
    trap 'rm -rf "$temporary"' EXIT
    pandoc report/[0-9][0-9]-*.md --resource-path=.:report -o "$temporary/report.docx"
    libreoffice -env:UserInstallation="file://$temporary/profile" --headless \
        --convert-to pdf --outdir "$temporary" "$temporary/report.docx"
    cp "$temporary/report.pdf" "$output"
fi
