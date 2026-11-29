#!/usr/bin/env bash
# Create a local Kubernetes cluster in Codespaces and deploy the API.
set -euo pipefail
cd "$(dirname "$0")/.."

KIND_VERSION=v0.33.0
KUBECTL_VERSION=v1.34.1
BIN="$HOME/.local/bin"
mkdir -p "$BIN"
export PATH="$BIN:$PATH"

# Download a program and refuse it if the published checksum does not match
fetch() { # url checksum_url destination
  local file expected
  file=$(mktemp)
  curl -fsSL "$1" -o "$file"
  expected=$(curl -fsSL "$2" | awk '{print $1}')
  echo "$expected  $file" | sha256sum -c - >/dev/null
  install -m 755 "$file" "$3"
  rm -f "$file"
}

if ! command -v kind >/dev/null; then
  URL="https://kind.sigs.k8s.io/dl/$KIND_VERSION/kind-linux-amd64"
  fetch "$URL" "$URL.sha256sum" "$BIN/kind"
fi
if ! command -v kubectl >/dev/null; then
  URL="https://dl.k8s.io/release/$KUBECTL_VERSION/bin/linux/amd64/kubectl"
  fetch "$URL" "$URL.sha256" "$BIN/kubectl"
fi

[ -f artifacts/random_forest.joblib ] || { echo "Missing artifacts/random_forest.joblib"; exit 1; }

if ! kind get clusters 2>/dev/null | grep -qx traffic; then
  IMAGE_OPTION=()
  # New Kubernetes releases need cgroup v2; older hosts get an older node image
  if [ "$(docker info --format '{{.CgroupVersion}}')" = "1" ]; then
    IMAGE_OPTION=(--image kindest/node:v1.34.11)
  fi
  kind create cluster --name traffic --config deployment/kubernetes/kind-cluster.yaml "${IMAGE_OPTION[@]}"
fi
kubectl config use-context kind-traffic

docker build -f deployment/docker/Dockerfile.api -t traffic-api:k8s .
kind load docker-image traffic-api:k8s --name traffic

kubectl apply -f deployment/kubernetes/manifests/namespace.yaml
kubectl apply -f deployment/kubernetes/manifests/
kubectl -n traffic rollout restart deployment/traffic-api
kubectl -n traffic rollout status deployment/traffic-api --timeout=300s
kubectl -n traffic get pods -o wide
