# 七个单 NPU 容器跑 VBench-I2V

每个容器先复制公共命令，再从表下的命令块中复制自己负责的那一行。每组跑九维，成功后自动汇总。重跑新批次时，七个容器使用同一个新的 `batch` 名称。

```bash
cd /mnt/jingkailuo/pipeline/FramePack-huawei
batch=vbench-i2v-6plus1-20261204

score_group() {
  local group="$1"
  local run_id="$2"
  local score_dir="../vbench_i2v_npu/results/$batch/$group"

  bash eval/teacache/vbench-I2V/run_ascend.sh \
    --videos-dir "outputs/$run_id/$group/eval" \
    --image-dir ../vbench_i2v_inputs/image_suite/origin \
    --output-dir "$score_dir" &&
  .venv/bin/python eval/teacache/vbench-I2V/cal_vbench.py --score_dir "$score_dir"
}
```

| 组别 | 输入视频数 |
| --- | ---: |
| vanilla100、vanilla50、teacache_slow、teacache_fast、arcache_slow、arcache_fast | 各 5590 |
| taylorseer | 5569 |

```bash
score_group vanilla100 f1-i2v-20261111-154445
score_group vanilla50 f1-i2v-20261113-150755
score_group teacache_slow f1-i2v-20261112-200434
score_group teacache_fast f1-i2v-20261113-151108
score_group arcache_slow f1-i2v-arcache-slow-order2-scalar-20261114-173713
score_group arcache_fast f1-i2v-arcache-fast-order2-scalar-20261114-173819
score_group taylorseer f1-i2v-taylorseer-order1-20261116-114820
```

汇总文件写入各组目录的 `scaled_results.json`。记录成绩时标注视频数，TaylorSeer 的样本范围比另外六组少 21 条。
