#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
APPLICANT_NAME="${APPLICANT_NAME:-申请人}"
MODEL_ROOT="${MODEL_ROOT:-}"
IMAGE_TAG="${IMAGE_TAG:-r2g3-track:20260825}"
SKIP_SAVE="${SKIP_SAVE:-0}"

required=(clearvoice_runtime campp eres2netv2 sensevoice paraformer firered_code firered_model)
stage_root="$ROOT/model"
stage_root="$(CDPATH= cd -- "$stage_root" && pwd)"
reuse_staged=0
if [[ -z "$MODEL_ROOT" ]]; then
  MODEL_ROOT="$stage_root"
  reuse_staged=1
elif [[ ! -d "$MODEL_ROOT" ]]; then
  echo "MODEL_ROOT must point to an audited offline model directory" >&2
  exit 2
fi
model_root_full="$(CDPATH= cd -- "$MODEL_ROOT" && pwd)"
rm -f -- "$stage_root/model_inventory.generated.json"
for name in "${required[@]}"; do
  [[ -d "$MODEL_ROOT/$name" ]] || { echo "Missing staged model directory: $MODEL_ROOT/$name" >&2; exit 2; }
  if [[ "$reuse_staged" != "1" ]]; then
    [[ "$model_root_full" != "$stage_root" && "$model_root_full" != "$stage_root"/* ]] || {
      echo "MODEL_ROOT must not be the package model directory when explicit staging is requested" >&2
      exit 2
    }
    destination="$stage_root/$name"
    case "$destination" in
      "$stage_root"/*) ;;
      *) echo "Refusing to stage outside model root: $destination" >&2; exit 2 ;;
    esac
    rm -rf -- "$destination"
    mkdir -p "$destination"
    cp -a "$MODEL_ROOT/$name/." "$destination/"
    find "$destination" -type d \( -name .git -o -name __pycache__ \) -prune -exec rm -rf -- {} +
  fi
done

python3 "$ROOT/generate_model_inventory.py" "$stage_root"

docker build --pull=false -t "$IMAGE_TAG" "$ROOT"
if [[ "$SKIP_SAVE" != "1" ]]; then
  docker save -o "$ROOT/$APPLICANT_NAME.tar" "$IMAGE_TAG"
  echo "saved=$ROOT/$APPLICANT_NAME.tar"
fi
echo "image=$IMAGE_TAG"
echo "docker save -o $APPLICANT_NAME.tar $IMAGE_TAG"
