#!/bin/bash
git add engine/remote.py
git commit -m "feat(remote): implement NanoGPT live model discovery and snapshotting (p1)"
git push origin main
# Find the prometheus process and kill it to trigger a restart
PID=$(pgrep -f 'prometheus')
if [ -n "$PID" ]; then
    kill -9 $PID
fi