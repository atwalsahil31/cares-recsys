#!/usr/bin/env bash
# Remaining CARES v2 jobs spread over two Kaggle accounts (each has its own 2 GPU slots / weekly quota):
#   sahilatwal255032001: cares2-kuairec-b (after cares2-kuairec-a)   [beauty-b, kuairec-a already running there]
#   saatwal:             cares2-ml1m-a now, cares2-ml1m-b after it
cd "$(dirname "$0")"
KAS=../tam_hindi_mt/kaggle_as.sh
st() { $KAS $1 kaggle kernels status $1/$2 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g'; }
JOBS=(  # account | slug | depends-on (same account, must be COMPLETE) | make_kernel args
  "saatwal|cares2-ml1m-a||-- all --dataset ml-1m --seeds 0,1"
  "sahilatwal255032001|cares2-kuairec-b|cares2-kuairec-a|--attach sahilatwal255032001/cares-kuairec --kernel-source sahilatwal255032001/cares2-kuairec-a -- all --dataset kuairec --seeds 0,1,2,3,4"
  "saatwal|cares2-ml1m-b|cares2-ml1m-a|--kernel-source saatwal/cares2-ml1m-a -- all --dataset ml-1m --seeds 0,1,2,3,4"
)
declare -A pushed
while true; do
  for j in "${JOBS[@]}"; do
    IFS='|' read -r acct slug dep args <<< "$j"
    [ -n "${pushed[$slug]}" ] && continue
    if [ -n "$dep" ]; then
      ds=$(st $acct $dep)
      case "$ds" in COMPLETE) ;; ERROR|CANCEL*) echo "$(date '+%a %H:%M') $dep $ds -> skip $slug"; pushed[$slug]=skip; continue;; *) continue;; esac
    fi
    python make_kernel.py --user $acct --slug "$slug" $args > /dev/null
    r=$($KAS $acct kaggle kernels push -p kaggle_kernel 2>&1 | tail -1)
    echo "$(date '+%a %H:%M') push $acct/$slug: $r"
    echo "$r" | grep -q successfully && pushed[$slug]=1
  done
  n=0; for j in "${JOBS[@]}"; do IFS='|' read -r a s _ _ <<< "$j"; [ -n "${pushed[$s]}" ] && n=$((n+1)); done
  [ $n -eq ${#JOBS[@]} ] && { echo "$(date '+%a %H:%M') all remaining CARES jobs pushed"; break; }
  sleep 300
done
