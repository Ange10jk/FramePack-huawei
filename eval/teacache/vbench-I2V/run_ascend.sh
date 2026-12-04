#!/usr/bin/env bash
set -e

entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
framepack=$(cd -- "$entry_dir/../../.." && pwd)
eval_root=$(cd -- "$framepack/../vbench_i2v_npu" && pwd)

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$eval_root/deps${PYTHONPATH:+:$PYTHONPATH}"
export VBENCH_CACHE_DIR="$eval_root/cache/vbench"
export TORCH_HOME="$eval_root/cache/torch"
export MPLCONFIGDIR="$eval_root/cache/matplotlib"

exec "$framepack/.venv/bin/python" -Bu "$entry_dir/run_vbench_i2v_npu.py" "$@"
