#!/bin/bash
# 终局1v3镜像对战：用法 bash tournament.sh MODEL TOTAL SEED_BASE
MODEL=$1
TOTAL=${2:-1000}
SEED_BASE=$3
[ -z "$SEED_BASE" ] && exit 1
cd /home/sine/mjtrain
rm -f final-$MODEL-*.jsonl final-$MODEL-*.jsonl.* final-$MODEL-*.log
cd /home/sine/spbench
PER=$((TOTAL/16))
REM=$((TOTAL%16))
for i in $(seq 0 15); do
  R=$PER
  if [ $i -lt $REM ]; then R=$((PER+1)); fi
  S=$((SEED_BASE + i*100))
  setsid /home/sine/mjtrain/venv/bin/python -u _dev/evo_sim.py --gen 0 --rounds $R \
    --seed $S --out /home/sine/mjtrain/final-$MODEL-$i.jsonl \
    --config /home/sine/mjtrain/final-config.json \
    --model-url http://127.0.0.1:8184/v1/chat/completions \
    > /home/sine/mjtrain/final-$MODEL-$i.log 2>&1 < /dev/null &
done
sleep 5
echo "LAUNCHED $(pgrep -cf evo_sim.py) workers for $MODEL $TOTAL games"
