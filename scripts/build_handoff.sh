#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pandoc --from=gfm 'docs/分工说明.md' -o 'docs/分工说明.docx'
