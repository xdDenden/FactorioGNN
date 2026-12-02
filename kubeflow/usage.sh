#!/usr/bin/env bash
# What the pod uses right now, against its limits: CPU (and how often the CPU limit throttles it), memory,
# shared memory, disk, number of Factorio servers. Use it to decide how many actors fit.
#
#   bash kubeflow/usage.sh          # one reading over 5 seconds
#   watch -n 10 bash kubeflow/usage.sh
set -uo pipefail
CG=/sys/fs/cgroup

read -r quota period < "$CG/cpu.max"
limit=$([[ $quota == max ]] && echo "none" || awk "BEGIN{printf \"%.1f\", $quota/$period}")

stat() { awk -v k="$1" '$1==k{print $2}' "$CG/cpu.stat"; }
u0=$(stat usage_usec); p0=$(stat nr_periods); t0=$(stat nr_throttled)
sleep 5
u1=$(stat usage_usec); p1=$(stat nr_periods); t1=$(stat nr_throttled)

cpus=$(awk "BEGIN{printf \"%.1f\", ($u1-$u0)/5000000}")
thr=$(awk "BEGIN{d=$p1-$p0; printf \"%.0f\", d>0 ? 100*($t1-$t0)/d : 0}")
mem=$(awk '{printf "%.1f", $1/2^30}' "$CG/memory.current")
memmax=$(awk '{ if ($1=="max") print "none"; else printf "%.1f", $1/2^30 }' "$CG/memory.max")
servers=$(pgrep -fc "factorio/bin/x64/factorio" || true)

echo "CPU      ${cpus} of ${limit} CPUs in use, throttled in ${thr}% of periods (above ~20%: too many actors)"
echo "Memory   ${mem} of ${memmax} GiB"
df -h /dev/shm | awk 'NR==2{print "Shm      " $3 " of " $2 " used"}'
df -h "$HOME" | awk 'NR==2{print "Disk     " $3 " of " $2 " used (" $4 " free)"}'
echo "Servers  ${servers} Factorio servers running"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
  --format=csv,noheader | awk -F', ' '{print "GPU      " $1 " busy, " $2 " of " $3 " (whole GPU, shared with other users)"}'
