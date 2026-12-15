#!/usr/bin/env bash
# Prepare two *new* source checkouts for collection or a downstream evaluator.
# Optional local Git mirrors can be supplied without reading their working trees.
set -euo pipefail
if [[ $# != 1 || $1 == --help || $1 == -h ]]; then
  echo 'Usage: bash deploy/prepare_sim.sh NEW_DEPENDENCY_DIRECTORY' >&2
  [[ $# == 1 ]] && exit 0 || exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
dst=$(realpath -m -- "$1")
mkdir -p -- "$(dirname -- "$dst")"
mkdir -- "$dst" || { echo 'Choose a new installation directory.' >&2; exit 1; }
checkout() {
  local name=$1 source=$2 rev=$3
  git init -q "$dst/$name"
  git -C "$dst/$name" fetch --quiet --no-tags --depth=1 --update-shallow "$source" "$rev"
  git -C "$dst/$name" checkout -q --detach FETCH_HEAD
  [[ $(git -C "$dst/$name" rev-parse HEAD) == "$rev" ]]
}
checkout robocasa "${ROBOCASA_SOURCE:-https://github.com/robocasa/robocasa.git}" be22d659b02db8f6d7f3a3c3edc742934fdcbaae
checkout robosuite "${ROBOSUITE_SOURCE:-https://github.com/ARISE-Initiative/robosuite.git}" 85abee228d1c43ab1939bce33028099945d453b4
suite=$dst/robosuite
patch=$here/patches/robosuite-panda-gripper.patch
git -C "$suite" apply --check "$patch"
git -C "$suite" apply "$patch"
(cd "$suite" && printf '%s  %s\n' 06712e319c352b3ebeb21bc5751dcb82d3d1a2fc1467f674a668717e54d2bd2c robosuite/models/assets/grippers/panda_gripper.xml | sha256sum -c -)
# Metadata only; no G1-D meshes or calibration data are included.
install -m 644 "$here/default_g1d.json" "$suite/robosuite/controllers/config/robots/default_g1d.json"
printf 'Prepared %s. Install these checkouts into a fresh Python 3.11 environment. See deploy/README.md for separately licensed assets.\n' "$dst"
