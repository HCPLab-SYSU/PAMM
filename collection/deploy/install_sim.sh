#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 1 && $1 == --help ]]; then echo 'Usage: bash deploy/install_sim.sh PREPARED_DEPS NEW_VENV'; exit 0; fi
[[ $# == 2 ]] || { echo 'Usage: bash deploy/install_sim.sh PREPARED_DEPS NEW_VENV' >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
deps=$(realpath -- "$1"); venv=$(realpath -m -- "$2")
[[ -f "$deps/robocasa/setup.py" && -f "$deps/robosuite/setup.py" ]] || { echo 'Run deploy/prepare_sim.sh first.' >&2; exit 1; }
[[ ! -e "$venv" && ! -L "$venv" ]] || { echo 'Choose a new virtual environment directory.' >&2; exit 1; }
python=${PYTHON311:-python3.11}
"$python" -c 'import sys; assert sys.version_info[:2] == (3,11), sys.version'
"$python" -m venv "$venv"
p="$venv/bin/python"
"$p" -m pip install 'setuptools<81' wheel
"$p" -m pip install -r "$here/requirements-collect.txt"
"$p" -m pip install --no-deps --no-build-isolation -e "$deps/robosuite" -e "$deps/robocasa"
"$p" -m pip install --no-deps --no-build-isolation -e "$here/../.."
"$p" "$here/check_sim.py"
printf 'Installed. Activate with: source %q/bin/activate\nNext: provision the kitchen assets as described in deploy/README.md.\n' "$venv"
