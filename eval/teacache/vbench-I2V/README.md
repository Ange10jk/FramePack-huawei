# 用 VBench-I2V 评测 FramePack 视频

上游 `VBench`（`fd18b3d`）位于 FramePack 仓库的同级目录。服务器路径为 `/mnt/jingkailuo/pipeline/VBench`。本目录的 `vbench2_i2v_full_info.json` 来自该提交，记录图文对及适用的指标。

### 逐维评测

在 CUDA PyTorch 环境中，从 FramePack 根目录运行。`--videos-dir` 指向一个生成组的 `eval/` 目录，里面应有 `<prompt>-<sample_index>.mp4`。`--image-dir` 指向生成时使用的参考图目录。

```powershell
python eval/teacache/vbench-I2V/run_vbench_i2v.py `
  --videos-dir outputs/f1-i2v-20261113-150755/vanilla50/eval `
  --image-dir vbench_i2v_inputs/image_suite/origin `
  --output-dir outputs/vbench-i2v-vanilla50
```

首次安装依赖和下载权重时，参见上游 README。I2V 还需要 `dreamsim` 和 `imageio`。服务器上的原图目录是 `../vbench_i2v_inputs/image_suite/origin`。

脚本按官方九维逐项评分，每维写出 `<dimension>_full_info.json` 和 `<dimension>_eval_results.json`。正式对比应使用完整的生成组，上游遇到缺失视频会给出警告。

### 汇总分数

```text
python eval/teacache/vbench-I2V/cal_vbench.py --score_dir outputs/vbench-i2v-vanilla50
```

输入是评测入口输出的九个 `*_eval_results.json`。`all_results.json` 保存九项原始分数，`scaled_results.json` 保存按上游公式计算的 Quality、I2V 和 Total 三项分数。汇总使用 CPU 即可。
