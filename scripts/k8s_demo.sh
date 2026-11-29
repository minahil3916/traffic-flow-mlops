#!/usr/bin/env bash
# Demonstrations:  bash scripts/k8s_demo.sh balance | kill | restart
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
K="kubectl -n traffic"
pods() { $K get pods -l app=traffic-api --field-selector=status.phase=Running -o name; }

# Send requests through the Service from inside the cluster and count failures
send() { # pod seconds_or_count
  $K exec "$1" -- python -c "
import time, urllib.request
ok = failed = 0
for _ in range($2):
    try:
        urllib.request.urlopen('http://traffic-api:8000/model-info', timeout=5).read(); ok += 1
    except Exception:
        failed += 1
    time.sleep(0.2)
print(f'Requests succeeded: {ok}, failed: {failed}')
"
}

client() {
  $K delete pod client --ignore-not-found --wait=true >/dev/null
  $K run client --image=traffic-api:k8s --image-pull-policy=Never --restart=Never \
    --command -- sleep 3600 >/dev/null
  $K wait --for=condition=Ready pod/client --timeout=60s >/dev/null
}

case "${1:-}" in
  balance)
    client
    START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    send client 60
    echo "Requests handled by each pod:"
    for pod in $(pods); do
      [ "$pod" = pod/client ] && continue
      echo "  $pod: $($K logs "$pod" --since-time="$START" | grep -c 'GET /model-info' || true)"
    done
    $K delete pod client --wait=false >/dev/null
    ;;
  kill)
    client
    echo "== Before"; $K get pods -l app=traffic-api
    send client 150 &
    sleep 5
    VICTIM=$(pods | head -1)
    echo "== Deleting $VICTIM while requests are running"
    $K delete "$VICTIM"
    wait
    $K rollout status deployment/traffic-api --timeout=180s
    echo "== After"; $K get pods -l app=traffic-api
    $K delete pod client --wait=false >/dev/null
    ;;
  restart)
    VICTIM=$(pods | head -1)
    echo "== Stopping the server process inside $VICTIM"
    $K exec "$VICTIM" -- sh -c 'kill 1'
    sleep 45
    echo "== The RESTARTS column shows that Kubernetes restarted the container"
    $K get pods -l app=traffic-api
    ;;
  *)
    echo "Usage: bash scripts/k8s_demo.sh balance|kill|restart"; exit 1
    ;;
esac
