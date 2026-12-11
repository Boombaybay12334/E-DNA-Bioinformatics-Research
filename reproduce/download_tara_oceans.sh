#!/usr/bin/env bash
set -euo pipefail

# Download Tara Oceans 18S V4 metabarcoding dataset from Zenodo record 17431325
# Reference: https://zenodo.org/records/17431325
OUT_DIR="${1:-data/tara_oceans}"
ZENODO_ID="17431325"

mkdir -p "${OUT_DIR}"
echo "[INFO] Fetching file list from Zenodo record ${ZENODO_ID} -> ${OUT_DIR}"

if command -v curl >/dev/null 2>&1; then
  URLS=$(curl -s "https://zenodo.org/api/records/${ZENODO_ID}" | python3 -c "
import json, sys
data = json.load(sys.stdin)
for f in data.get('files', []):
    print(f['key'], f['links']['self'])
")
else
  echo "[ERROR] curl is required to query Zenodo API." >&2
  exit 1
fi

echo "${URLS}" | while read -r fname url; do
  [ -z "${fname}" ] && continue
  echo "[INFO] Downloading ${fname}..."
  curl -L --fail --retry 3 -o "${OUT_DIR}/${fname}" "${url}"
done

echo "[DONE] Tara Oceans files saved to ${OUT_DIR}"
