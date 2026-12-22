#!/bin/bash
# Opens the status screen full-screen on the Pi's own display (:0).
export DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority
pkill -f "dashboard.py" 2>/dev/null
nohup xfce4-terminal --fullscreen --hide-menubar --hide-toolbar --hide-scrollbar \
  --font="DejaVu Sans Mono 12" --title="UGB durum" \
  -x python3 $HOME/ugb/scripts/pi_dashboard/dashboard.py >/dev/null 2>&1 &
