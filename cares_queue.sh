#!/usr/bin/env bash
# CARES GPU queue on Kaggle account sahilatwal255032001 (max 2 GPU sessions; TAM jobs hold both slots at start).
#   beauty-a (seeds 0,1 incl. Pareto sweep)  <- starts when TAM tam-po-nll-s42 ends
#   ml1m-a   (seeds 0,1 incl. Pareto sweep)  <- starts when TAM tam-po-huge-s44 ends
#   beauty-b / ml1m-b (seeds 2,3,4 + analyze over all 5) <- start when their -a kernel completes (resumes from its output)
cd "$(dirname "$0")"
U=sahilatwal255032001
KA="../tam_hindi_mt/kaggle_as.sh $U kaggle"
st() { $KA kernels status $U/$1 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g'; }
push() {  # slug, make_kernel args...
  local slug=$1; shift
  python make_kernel.py --user $U --slug "$slug" "$@" >/dev/null && \
  r=$($KA kernels push -p kaggle_kernel 2>&1 | tail -1)
  echo "$(date '+%a %H:%M') push $slug: $r"
  echo "$r" | grep -q "successfully"
}
declare -A done_
[ -n "$SKIP_BA" ] && done_[ba]=1   # beauty-a already pushed
while true; do
  if [ -z "${done_[ba]}" ]; then case "$(st tam-po-nll-s42)" in RUNNING|QUEUED) ;; *)
      push cares-beauty-a -- all --dataset beauty --seeds 0,1 && done_[ba]=1;; esac; fi
  if [ -z "${done_[ma]}" ]; then case "$(st tam-po-huge-s44)" in RUNNING|QUEUED) ;; *)
      push cares-ml1m-a -- all --dataset ml-1m --seeds 0,1 && done_[ma]=1;; esac; fi
  for ds in beauty ml1m; do
    k=${ds:0:1}b; [ -n "${done_[$k]}" ] && continue
    [ -z "${done_[${ds:0:1}a]}" ] && continue
    s=$(st cares-$ds-a)
    case "$s" in
      COMPLETE) d=$([ $ds = ml1m ] && echo ml-1m || echo beauty)
                push cares-$ds-b --kernel-source $U/cares-$ds-a -- all --dataset $d --seeds 0,1,2,3,4 && done_[$k]=1;;
      ERROR|CANCEL*) echo "$(date '+%a %H:%M') cares-$ds-a status $s -> chain stopped"; done_[$k]=1;;
    esac
  done
  if [ -n "${done_[bb]}" ] && [ -n "${done_[mb]}" ]; then echo "$(date '+%a %H:%M') all CARES jobs pushed"; break; fi
  sleep 300
done
