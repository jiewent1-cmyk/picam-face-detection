#!/bin/bash
cd "$(dirname "$0")"
# 设置显示环境变量（树莓派通常使用 :0）
export DISPLAY=:0
# 允许本地 X11 连接
xhost +local: 2>/dev/null || true
source ~/anaconda3/etc/profile.d/conda.sh
conda activate picam-face-detection
python3 main.py
