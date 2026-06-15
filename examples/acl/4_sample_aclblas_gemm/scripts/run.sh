#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

echo "[INFO] The sample starts to run"
cd "${script_path}/../out"
./main
