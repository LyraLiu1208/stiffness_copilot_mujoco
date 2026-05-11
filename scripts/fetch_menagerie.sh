#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${ROOT_DIR}/third_party/mujoco_menagerie"
URL="https://github.com/google-deepmind/mujoco_menagerie"

if [ ! -d "${TARGET}/.git" ]; then
  git clone --depth=1 --filter=blob:none --sparse "${URL}" "${TARGET}"
fi

git -C "${TARGET}" sparse-checkout set --skip-checks \
  franka_emika_panda \
  franka_fr3 \
  README.md \
  LICENSE

git -C "${TARGET}" rev-parse --short HEAD

