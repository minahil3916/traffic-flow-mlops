#!/usr/bin/env bash
# Install Kubeflow Pipelines on a local kind cluster in Codespaces.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
KFP_VERSION=2.18.0
SDK_VERSION=2.18.2
REPO="github.com/kubeflow/pipelines/manifests/kustomize"

command -v kind >/dev/null || { echo "Run scripts/k8s_setup.sh once to install kind"; exit 1; }
[ -f data/raw/pems04.npz ] || { echo "Missing data/raw/pems04.npz (dvc pull)"; exit 1; }
FREE_GB=$(df -BG --output=avail /workspaces 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt 12 ] && ! kind get clusters 2>/dev/null | grep -qx kfp; then
  echo "Only ${FREE_GB} GB free; at least 12 GB is needed"; exit 1
fi

# The pipeline SDK has its own environment so it cannot change the project packages
if [ ! -x "$HOME/kfp-venv/bin/python" ]; then
  python -m pip install -q uv
  python -m uv venv -q -p 3.12 "$HOME/kfp-venv"
  python -m uv pip install -q -p "$HOME/kfp-venv/bin/python" "kfp==$SDK_VERSION"
fi

if ! kind get clusters 2>/dev/null | grep -qx kfp; then
  OPTIONS=()
  if [ "$(docker info --format '{{.CgroupVersion}}')" = "1" ]; then
    OPTIONS=(--image kindest/node:v1.34.11)
  fi
  kind create cluster --name kfp "${OPTIONS[@]}"
fi
kubectl config use-context kind-kfp

docker build --network=host --build-arg PIP_DEFAULT_TIMEOUT=100 --build-arg PIP_RETRIES=10 -f kubeflow/Dockerfile.ml -t traffic-ml:v1 .
kind load docker-image traffic-ml:v1 --name kfp
# The cluster has its own copy now; free the disk space on the host
docker rmi traffic-ml:v1 >/dev/null
docker builder prune -af >/dev/null

kubectl apply -k "$REPO/cluster-scoped-resources?ref=$KFP_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "$REPO/env/platform-agnostic?ref=$KFP_VERSION"
# SeaweedFS sizes its volumes from free disk; on a small disk it finds none, so set a fixed small size
kubectl -n kubeflow patch deploy seaweedfs --type=json -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"-volume.max=10"},{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"-master.volumeSizeLimitMB=512"}]'
echo "Waiting for Kubeflow to start (this can take 10 minutes or more)..."
kubectl -n kubeflow wait --for=condition=Available deployment --all --timeout=1500s
kubectl -n kubeflow get pods

"$HOME/kfp-venv/bin/python" kubeflow/pipeline.py
echo
echo "Ready. In a new terminal run:"
echo "  kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8081:80"
