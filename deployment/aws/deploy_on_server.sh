#!/bin/bash
# Runs on the EC2 server. Starts the new image and restores the old one if it is unhealthy.
# Usage: deploy_on_server.sh IMAGE_URI AWS_REGION
set -euo pipefail
IMAGE="$1"
REGION="$2"
NAME=traffic-api

aws ecr get-login-password --region "$REGION" |
  docker login --username AWS --password-stdin "${IMAGE%%/*}"
docker pull --quiet "$IMAGE"
PREVIOUS=$(docker inspect --format '{{.Config.Image}}' "$NAME" 2>/dev/null || true)

start() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --restart unless-stopped -p 8000:8000 \
    --log-driver awslogs \
    --log-opt awslogs-region="$REGION" \
    --log-opt awslogs-group=/traffic-api \
    --log-opt awslogs-create-group=true \
    "$1"
}

healthy() {
  for _ in $(seq 1 30); do
    curl -fsS http://127.0.0.1:8000/health 2>/dev/null && return 0
    sleep 3
  done
  return 1
}

if start "$IMAGE" && healthy; then
  echo
  echo "Deployed $IMAGE"
  docker image prune -af >/dev/null
  exit 0
fi

echo "Deployment failed for $IMAGE"
docker logs --tail 30 "$NAME" || true
if [ -n "$PREVIOUS" ]; then
  echo "Rolling back to $PREVIOUS"
  start "$PREVIOUS" && healthy && echo && echo "Rollback succeeded"
fi
exit 1
