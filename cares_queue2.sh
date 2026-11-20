#!/usr/bin/env bash
# CARES v2 pipeline on Kaggle account sahilatwal255032001, AFTER the TAM jobs (TAM keeps priority):
#  - starts only once the TAM queue has pushed tam-qe-sensitivity;
#  - while the TAM queue is still running, at most ONE CARES kernel runs, so TAM always has a free slot;
#  - "-a" kernels: seeds 0,1 (Pareto sweep, knob selection, trade-off sweep, validity tests);
#    "-b" kernels: seeds 0-4 resumed from the "-a" output (+ analyze).
# Order: Beauty, KuaiRec, MovieLens-1M.
cd "$(dirname "$0")"
U=sahilatwal255032001
KA="../tam_hindi_mt/kaggle_as.sh $U kaggle"
TAMLOG=../tam_hindi_mt/tam_queue_255.log
st() { $KA kernels status $U/$1 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g'; }
JOBS=(  # slug | depends-on (must be COMPLETE) | make_kernel args
  "cares2-beauty-a||-- all --dataset beauty --seeds 0,1"
  "cares2-kuairec-a||--attach $U/cares-kuairec -- all --dataset kuairec --seeds 0,1"
  "cares2-beauty-b|cares2-beauty-a|--kernel-source $U/cares2-beauty-a -- all --dataset beauty --seeds 0,1,2,3,4"
  "cares2-ml1m-a||-- all --dataset ml-1m --seeds 0,1"
  "cares2-kuairec-b|cares2-kuairec-a|--attach $U/cares-kuairec --kernel-source $U/cares2-kuairec-a -- all --dataset kuairec --seeds 0,1,2,3,4"
  "cares2-ml1m-b|cares2-ml1m-a|--kernel-source $U/cares2-ml1m-a -- all --dataset ml-1m --seeds 0,1,2,3,4"
)
declare -A pushed
until grep -q "tam-qe-sensitivity: .*successfully" "$TAMLOG" 2>/dev/null; do sleep 300; done
echo "$(date '+%a %H:%M') TAM QE job pushed -> CARES queue starts"
while true; do
  tam_done=$(grep -c "all TAM jobs pushed" "$TAMLOG" 2>/dev/null)
  limit=$([ "$tam_done" -ge 1 ] && echo 2 || echo 1)
  running=0
  for j in "${JOBS[@]}"; do s=${j%%|*}; [ -n "${pushed[$s]}" ] && case "$(st $s)" in RUNNING|QUEUED) running=$((running+1));; esac; done
  for j in "${JOBS[@]}"; do
    IFS='|' read -r slug dep args <<< "$j"
    [ -n "${pushed[$slug]}" ] && continue
    [ "$running" -ge "$limit" ] && break
    if [ -n "$dep" ]; then
      ds=$(st $dep)
      case "$ds" in COMPLETE) ;; ERROR|CANCEL*) echo "$(date '+%a %H:%M') $dep $ds -> skip $slug"; pushed[$slug]=skip; continue;; *) continue;; esac
    fi
    python make_kernel.py --user $U --slug "$slug" $args > /dev/null
    r=$($KA kernels push -p kaggle_kernel 2>&1 | tail -1)
    echo "$(date '+%a %H:%M') push $slug: $r"
    if echo "$r" | grep -q successfully; then pushed[$slug]=1; running=$((running+1)); else break; fi
  done
  n=0; for j in "${JOBS[@]}"; do [ -n "${pushed[${j%%|*}]}" ] && n=$((n+1)); done
  [ $n -eq ${#JOBS[@]} ] && { echo "$(date '+%a %H:%M') all CARES v2 jobs pushed"; break; }
  sleep 300
done
