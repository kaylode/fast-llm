#!/usr/bin/env bash
set -euo pipefail

# Publish a Docker image to Docker Hub (login + tag + push)
#
# Supports reading variables from .env:
#   DOCKERHUB_USERNAME, DOCKERHUB_TOKEN or DOCKERHUB_PASSWORD
#   IMAGE (local image, default: fast-llm:latest)
#   REMOTE_IMAGE (e.g. user/fast-llm:latest)
#   REMOTE_REPO (repo name only, default: fast-llm)
#   TAG (default: latest)
#
# CLI options override env:
#   --local-image <name:tag>
#   --remote-image <namespace/repo:tag>
#   --username <dockerhub-username>
#   --token <dockerhub-token> | --password <dockerhub-password>
#
# Example:
#   ./scripts/publish-image.sh \
#     --local-image fast-llm:latest \
#     --remote-image myuser/fast-llm:0.1.0 \
#     --username myuser \
#     --token $DOCKERHUB_TOKEN

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

usage() {
  cat <<EOF
Usage: $0 [--local-image name:tag] [--remote-image namespace/repo:tag] [--username USER] [--token TOKEN | --password PASS]

Description:
  Logs in to Docker Hub, tags the local image, and pushes it to the remote repository.

Environment variables (can be defined in .env):
  DOCKERHUB_USERNAME       Docker Hub username
  DOCKERHUB_TOKEN          Docker Hub access token (preferred)
  DOCKERHUB_PASSWORD       Docker Hub password (not recommended)
  IMAGE                    Local image name:tag (default: fast-llm:latest)
  REMOTE_IMAGE             Remote image namespace/repo:tag (overrides split vars)
  REMOTE_REPO              Repository name (default: fast-llm)
  TAG                      Tag for remote image (default: latest)

CLI Options:
  --local-image <name:tag>           Local image to publish
  --remote-image <namespace/repo:tag> Full remote image name
  --username <user>                  Docker Hub username
  --token <token>                    Docker Hub access token (preferred)
  --password <pass>                  Docker Hub password (not recommended)
  -h, --help                         Show this help message

Notes:
  - A credential is required for login: either --token/DOCKERHUB_TOKEN or --password/DOCKERHUB_PASSWORD.
  - docker CLI must be available; publishing with udocker is not supported.
  - Create a Docker Hub access token at: https://app.docker.com/settings/personal-access-tokens

Example:
  # Using .env file
  echo 'DOCKERHUB_USERNAME=myuser' >> .env
  echo 'DOCKERHUB_TOKEN=dckr_pat_xxx' >> .env
  ./scripts/publish-image.sh

  # Using CLI arguments
  ./scripts/publish-image.sh \\
    --local-image fast-llm:latest \\
    --remote-image myuser/fast-llm:v1.0 \\
    --username myuser \\
    --token dckr_pat_xxx
EOF
}

# Load .env if present
if [ -f .env ]; then
  echo -e "${YELLOW}Loading variables from .env file...${NC}"
  # shellcheck disable=SC2046
  export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

# Default values
LOCAL_IMAGE=${IMAGE:-fast-llm:latest}
REMOTE_IMAGE=${REMOTE_IMAGE:-}
REMOTE_REPO=${REMOTE_REPO:-fast-llm}
TAG=${TAG:-latest}
USERNAME=${DOCKERHUB_USERNAME:-}
TOKEN=${DOCKERHUB_TOKEN:-}
PASSWORD=${DOCKERHUB_PASSWORD:-}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-image)
      LOCAL_IMAGE="$2"
      shift 2
      ;;
    --remote-image)
      REMOTE_IMAGE="$2"
      shift 2
      ;;
    --username)
      USERNAME="$2"
      shift 2
      ;;
    --token)
      TOKEN="$2"
      shift 2
      ;;
    --password)
      PASSWORD="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo -e "${RED}Error: Unknown option: $1${NC}" >&2
      usage
      exit 1
      ;;
  esac
done

# Check if docker is installed
if ! command -v docker >/dev/null 2>&1; then
  echo -e "${RED}Error: docker CLI is not installed or not in PATH.${NC}" >&2
  echo "Please install Docker first: https://docs.docker.com/get-docker/" >&2
  exit 1
fi

# Derive remote image if not provided explicitly
if [ -z "$REMOTE_IMAGE" ]; then
  if [ -z "$USERNAME" ]; then
    echo -e "${RED}Error: either --remote-image must be provided or DOCKERHUB_USERNAME/--username must be set to construct it.${NC}" >&2
    exit 1
  fi
  REMOTE_IMAGE="${USERNAME}/${REMOTE_REPO}:${TAG}"
  echo -e "${YELLOW}Remote image not specified, using: ${REMOTE_IMAGE}${NC}"
fi

# Choose credential (token preferred over password)
CRED="${TOKEN:-${PASSWORD:-}}"
if [ -z "$USERNAME" ] || [ -z "$CRED" ]; then
  echo -e "${RED}Error: missing Docker Hub credentials.${NC}" >&2
  echo "Provide --username and --token (preferred) or --password," >&2
  echo "or set DOCKERHUB_USERNAME and DOCKERHUB_TOKEN/DOCKERHUB_PASSWORD in env/.env." >&2
  echo "" >&2
  echo "To create a Docker Hub access token, visit:" >&2
  echo "https://app.docker.com/settings/personal-access-tokens" >&2
  exit 1
fi

# Check if local image exists
if ! docker image inspect "$LOCAL_IMAGE" >/dev/null 2>&1; then
  echo -e "${RED}Error: Local image '${LOCAL_IMAGE}' not found.${NC}" >&2
  echo "Build the image first with: make build" >&2
  exit 1
fi

# Login to Docker Hub
echo ""
echo -e "${GREEN}Step 1/3: Logging in to Docker Hub as ${USERNAME}...${NC}"
if echo "$CRED" | docker login -u "$USERNAME" --password-stdin 2>&1 | grep -q "Login Succeeded"; then
  echo -e "${GREEN}✓ Login successful${NC}"
else
  echo -e "${RED}✗ Login failed${NC}" >&2
  echo "Please check your credentials and try again." >&2
  exit 1
fi

# Tag the image
echo ""
echo -e "${GREEN}Step 2/3: Tagging ${LOCAL_IMAGE} → ${REMOTE_IMAGE}${NC}"
if docker tag "$LOCAL_IMAGE" "$REMOTE_IMAGE"; then
  echo -e "${GREEN}✓ Tagging successful${NC}"
else
  echo -e "${RED}✗ Tagging failed${NC}" >&2
  exit 1
fi

# Push the image
echo ""
echo -e "${GREEN}Step 3/3: Pushing ${REMOTE_IMAGE} to Docker Hub...${NC}"
if docker push "$REMOTE_IMAGE"; then
  echo ""
  echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo -e "${GREEN}✓ Success! Image published to Docker Hub${NC}"
  echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo ""
  echo "Image: ${REMOTE_IMAGE}"
  echo "Pull command: docker pull ${REMOTE_IMAGE}"
  echo "View on Docker Hub: https://hub.docker.com/r/${REMOTE_IMAGE%%:*}"
  echo ""
else
  echo -e "${RED}✗ Push failed${NC}" >&2
  exit 1
fi

# Logout for security (optional)
docker logout >/dev/null 2>&1 || true
echo -e "${YELLOW}Logged out from Docker Hub${NC}"
