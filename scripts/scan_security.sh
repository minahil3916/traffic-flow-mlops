#!/usr/bin/env bash
# Scan Python dependencies and the API image. Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/.."
# Trivy 0.69.4 to 0.69.6 were published after a supply chain attack; 0.69.3 is a known safe release
TRIVY_VERSION=0.69.3

mkdir -p reports/security
echo "== Dependency scan (pip-audit)"
python -m pip install -q pip-audit
pip-audit -r deployment/flask_api/requirements.txt | tee reports/security/pip_audit.txt

echo "== Image scan (Trivy $TRIVY_VERSION)"
docker build -q -f deployment/docker/Dockerfile.api -t traffic-api:scan . >/dev/null
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
  "aquasec/trivy:$TRIVY_VERSION" image --severity HIGH,CRITICAL --ignore-unfixed \
  traffic-api:scan | tee reports/security/trivy_image.txt
