#!/bin/bash
# T23: the car's start-up service (pi/legocar.service runs this at boot). Forever: wait for the hub, then for
# its button; each press drives once with the current policy until the button is pressed again, the car is
# stuck, or 30 min pass. The policy is the file named in policies/current.txt (pi/push_to_pi.py writes it),
# else the newest policies/*.onnx. Logs: logs/autodrive_<date>.log, plus car_loop.py's usual run logs.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
while true; do
  POL="policies/$(cat policies/current.txt 2>/dev/null)"
  [ -f "$POL" ] || POL=$(ls -t policies/*.onnx 2>/dev/null | head -1)
  LOG="logs/autodrive_$(date +%Y%m%d).log"
  if [ -z "$POL" ]; then echo "$(date) no policy in policies/" >> "$LOG"; sleep 30; continue; fi
  echo "$(date) waiting for the hub, policy $POL" >> "$LOG"
  python3 pi/car_loop.py --wait-button --policy "$POL" --seconds 1800 --guard recover --print-every 2 >> "$LOG" 2>&1
  sleep 5
done
