#!/usr/bin/env bash
set -euo pipefail
cd "${ZS_CMR_ROOT:-$HOME/codes/ZS-CMR}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONFAULTHANDLER=1
PY=python
batch=20261110_retry1
for task in coco2017:3 nuswide:1 nuswide:2 nuswide:3; do
 ds=${task%:*};fold=${task#*:}
 "$PY" -c 'import shutil; free=shutil.disk_usage(__import__("os").environ.get("ZS_CMR_ROOT",__import__("os").path.expanduser("~/codes/ZS-CMR"))).free; print("FREE_BYTES",free,flush=True); assert free>5800000000,"Insufficient disk reserve for atomic recovery checkpoint; no training started"'
 out="methods/papers/PuXIM/runs/$batch/${ds}_f${fold}_seed2024"
 mkdir -p "methods/papers/PuXIM/logs/$batch"
 "$PY" -u -m tools.experiments.depro_puxim.run_retry --method PuXIM --dataset "$ds" --fold "$fold" --output "$out" 2>&1 | tee "methods/papers/PuXIM/logs/$batch/${ds}_f${fold}.log"
done
echo RETRY_ALL_COMPLETE
