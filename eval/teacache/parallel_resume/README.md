# FramePack 七组并行生成

两个入口都能在任意单卡容器上启动一个组。同组多个容器使用相同的 run ID 和组名，靠共享样本锁分工。每个容器默认用自己的 `npu:0`。

## 开新任务

在任意一个容器的 FramePack-huawei 仓库根目录初始化一次。省略 `--groups` 时初始化全部七组。

```bash
.venv/bin/python -Bu eval/teacache/parallel_resume/oom_defer.py init \
  --run-id f1-i2v-vanilla-teacache \
  --groups vanilla100 vanilla50 teacache_slow teacache_fast
```

在各容器中分别加载 CANN，再用对应的组名启动。下面的例子启动 Vanilla100。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
.venv/bin/python -Bu eval/teacache/parallel_resume/oom_defer.py \
  --run-id f1-i2v-vanilla-teacache --group vanilla100
```

- `oom_retry.py` 在重启进程后优先重试 OOM 视频，再继续这张卡上的队列。
- `oom_defer.py` 先跑完组内本轮其余视频，再重试 OOM 视频。
- 两者默认每个样本最多额外重试两次，每次 OOM 后等 30 秒再启动新进程。用 `--oom-retries` 和 `--oom-delay` 调整。同一组的 worker 使用同一种策略和同一个重试上限。
- 续跑时再执行同一条命令。入口会跳过已经发布的样本，恢复写到一半的发布事务。加 `--retry-failed` 可以重试其他错误导致的失败。
- 用 `status --run-id ...` 查看进度，用 `audit --run-id ...` 校验输出。

## 调用链和计时

`oom_defer.py` 或 `oom_retry.py` 调用同一个 `worker.py`。生成复用 `experiments/run_f1_i2v.py`，ARCache 两组使用 `experiments_arcache_order2_scalar/`，TaylorSeer 额外加载 `accelerate_mode/taylorseer.py`。步数、阈值等沿用对应组的原始配置。

计时保存在 `outputs/<run-id>/<group>/records/`。其中 `seconds` 沿用原 worker 到原始 MP4 写出的时间范围，`denoise_seconds` 是逐段同步 NPU 后累计的 UniPC 去噪耗时。记录还包括输入编码、VAE 解码、PNG 写出、MP4 编码和写出、评测视频转封装及发布的分项用时。
