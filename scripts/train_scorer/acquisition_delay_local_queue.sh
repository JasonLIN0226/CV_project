#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/acquisition_delay_local_20261213
script=scripts/train_scorer/acquisition_delay_local.sh
date
while tmux -L cvwm1212 has-session -t '=delay-v5c-prep' 2>/dev/null; do
    sleep 30
done
test -s "$out/tables.json"
bash "$script" check
while [[ ! -s runs/acquisition_learned_mac_20261213/v5c/targets_43.json ]] && tmux -L cvwm1212 has-session -t '=target1' 2>/dev/null; do
    sleep 30
done
date
bash "$script" fit
date
bash "$script" score
date
