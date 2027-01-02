#!/bin/bash
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
#
# A CI cell's memory over time, for the post-mortem of a cell the runner's
# OOM killer or the job timeout ended: every VX_MEM_SAMPLE_S seconds (10),
# `free -m` and the 10 processes with the largest RSS, appended to FILE.
#
#   ci/mem_sampler.sh start FILE      returns at once; samples in the background
#   ci/mem_sampler.sh stop FILE [RC]  kills the sampler; RC 0 deletes FILE
#
# It never fails or slows its caller: it runs at nice 19, writes to FILE only
# and always exits 0. The sampler leads its own process group (FILE.pid), so
# stop kills a sample in flight with it.

cmd=$1 file=$2

case "$cmd" in
start)
  [ -n "$file" ] && : 2>/dev/null >>"$file" || exit 0
  setsid nice -n 19 bash "$0" loop "$file" </dev/null >/dev/null 2>&1 &
  echo $! 2>/dev/null >"$file.pid"
  ;;
loop)
  while :; do
    {
      echo "== $(date -u +%FT%TZ)"
      free -m
      echo "    PID   RSS_MB COMMAND"
      ps -eo pid=,rss=,args= --sort=-rss | head -n 10 |
        awk '{ pid = $1; rss = $2; $1 = $2 = ""; sub(/^ +/, "")
               printf "%7d %8d %s\n", pid, rss / 1024, substr($0, 1, 120) }'
    } 2>/dev/null >>"$file"
    sleep "${VX_MEM_SAMPLE_S:-10}"
  done
  ;;
stop)
  pid=$(cat "$file.pid" 2>/dev/null)
  if [ -n "$pid" ]; then
    kill -TERM -- "-$pid" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 -- "-$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL -- "-$pid" 2>/dev/null
  fi
  rm -f "$file.pid"
  [ "${3:-1}" = 0 ] && rm -f "$file"
  ;;
esac
exit 0
