#!/bin/bash
set -e

export PATH="$HOME/.pyenv/bin:$PATH"
eval "$(pyenv init -)"
pyenv activate pycam3

# Evitar buffer en Python
export PYTHONUNBUFFERED=1

# Listener en segundo plano con salida visible
# Emisor
python3 get_cam_ball_mov_realsense_d435.py

kill $LISTENER_PID
echo "Listener detenido"