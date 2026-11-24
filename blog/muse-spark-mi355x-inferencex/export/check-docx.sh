#!/bin/bash
# Render the Word export to PDF with LibreOffice in a throwaway container, to look at its layout.
# Usage: bash export/check-docx.sh <output-dir>   (needs docker and an Ubuntu 24.04 based image)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?output directory}
IMAGE=${IMAGE:-rocm/dev-ubuntu-24.04:7.2.2-complete}
mkdir -p "$OUT"; chmod 777 "$OUT"
cp "$HERE/muse-spark-mi355x-tokenspeed.docx" "$OUT/"
docker run --rm --network host --entrypoint bash -v "$OUT":/work "$IMAGE" -c '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null 2>&1
  apt-get install -y -qq --no-install-recommends libreoffice-writer-nogui fonts-crosextra-carlito \
    fonts-crosextra-caladea fonts-liberation fonts-dejavu-core fonts-inconsolata >/tmp/apt.log 2>&1
  cd /work && HOME=/tmp soffice --headless --convert-to pdf muse-spark-mi355x-tokenspeed.docx >/dev/null 2>&1
  chmod a+rw /work/*'
ls -la "$OUT"
