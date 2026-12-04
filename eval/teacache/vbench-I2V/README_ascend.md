# 在昇腾上运行 VBench-I2V

从 `/mnt/jingkailuo/pipeline/FramePack-huawei` 运行。启动脚本使用现有的 `.venv` 和 CANN，从同级 `vbench_i2v_npu/` 加载评测依赖和权重缓存。官方 VBench 代码仍从同级 `VBench/` 加载。

```bash
bash eval/teacache/vbench-I2V/run_ascend.sh \
  --videos-dir outputs/f1-i2v-20261113-150755/vanilla50/eval \
  --image-dir ../vbench_i2v_inputs/image_suite/origin \
  --output-dir ../vbench_i2v_npu/results/vanilla50
```

默认运行九维，`--dimensions` 可以指定待跑的维度。冒烟用 `--full-info` 传小样本元数据，输出放在独立目录。视频解码、取帧、模型和评分由官方 VBench 调用。评测结果格式与 CUDA 入口相同。

服务器的解码库由原版 Decord `v0.6.0`（`6a3617c`）以 CPU 模式编译，链接 Ubuntu ARM64 的系统 FFmpeg `4.4.2-0ubuntu0.22.04.1`。源码及构建产物位于 `../vbench_i2v_npu/build/decord-0.6.0-ffmpeg44/source`。启动脚本优先从该目录加载 Decord。重建时使用同版本的开发头文件，并将 `FFMPEG_DIR` 指向包含这些头文件和系统运行库链接的本地前缀。

服务器环境中的额外 Python 包位于 `../vbench_i2v_npu/deps`，模型缓存位于 `../vbench_i2v_npu/cache`。复制环境时保留 Decord 构建、VBench 缓存和 Torch Hub 源码、权重目录。PyTorch、torch_npu、torchvision 和 OpenCV 由原 `.venv` 提供。

九项结果齐备后，可在 CPU 上汇总：

```bash
.venv/bin/python eval/teacache/vbench-I2V/cal_vbench.py \
  --score_dir ../vbench_i2v_npu/results/vanilla50
```
