#!/bin/bash
# 全自动流水线：等待4个生成进程结束 → 合并日志 → 并行转换 → 去重重训 → 冒烟就绪标记
cd /home/sine/mortal-run
PY=~/anaconda3/envs/baseline_py311/bin/python

echo "[$(date +%T)] waiting for 4 gen processes..."
while pgrep -f "mortal_gen_x16.py|mortal_gen_b2.py|mortal_gen_b3.py|mortal_gen_b4.py" > /dev/null; do
  sleep 60
done
echo "[$(date +%T)] all gen done"

# 合并日志（文件名含 seed，互不冲突，用软链）
mkdir -p logs_all && rm -f logs_all/*.json.gz
for d in logs_x16 logs_b2 logs_b3 logs_b4; do
  find /home/sine/mortal-run/$d -name '*.json.gz' -exec ln -t /home/sine/mortal-run/logs_all/ {} +
done
N=$(ls logs_all | wc -l)
echo "[$(date +%T)] merged $N log files"

# 并行转换（12 路 node solver）
$PY mortal_to_npz_par.py --logs /home/sine/mortal-run/logs_all \
    --out /home/sine/mjtrain/encoder/data_x64k.npz --workers 12 \
    > /home/sine/mortal-run/convert_x64k.log 2>&1
echo "[$(date +%T)] convert rc=$?"
tail -2 /home/sine/mortal-run/convert_x64k.log

# 去重重训
cd /home/sine/mjtrain/encoder
$PY dedup_train2.py /home/sine/mjtrain/encoder/data_x64k.npz \
    /home/sine/mjtrain/encoder/model_x64k.pt > dedup_x64k.log 2>&1
echo "[$(date +%T)] train rc=$?"
tail -3 dedup_x64k.log
echo PIPELINE_DONE > /home/sine/mortal-run/PIPELINE_DONE
echo "[$(date +%T)] pipeline complete"
