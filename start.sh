#!/bin/bash
# 快速启动脚本 - 停止旧进程并启动人脸检测程序

# 切换到脚本所在目录
cd "$(dirname "$0")"

# 停止所有相关的Python进程
echo "正在停止旧的Python进程..."
pkill -f "python3 main.py" 2>/dev/null
sleep 1

# 设置显示环境变量（树莓派通常使用 :0）
export DISPLAY=:0

# 允许本地 X11 连接
xhost +local: 2>/dev/null || true

# 激活conda环境并运行程序
echo "正在启动程序..."
source ~/anaconda3/etc/profile.d/conda.sh
conda activate picam-face-detection
python3 main.py

