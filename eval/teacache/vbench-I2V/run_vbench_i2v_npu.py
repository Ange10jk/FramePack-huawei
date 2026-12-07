import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from run_vbench_i2v import DIMENSIONS, FULL_INFO, VBENCH


def adapt_device(dimension, device, cache):
    if dimension in {"background_consistency", "aesthetic_quality", "i2v_background"}:
        import clip

        clip.load = partial(clip.load, download_root=str(cache / "clip_model"))

    if dimension == "i2v_background":
        import torch
        from dreamsim import dreamsim
        from vbench2_beta_i2v import i2v_background

        def load_dreamsim(pretrained):
            hub_dir = torch.hub.get_dir()
            try:
                return dreamsim(pretrained=pretrained, device=device, cache_dir=str(cache / "dreamsim"))
            finally:
                torch.hub.set_dir(hub_dir)

        i2v_background.dreamsim = load_dreamsim
    elif dimension == "motion_smoothness":
        import torch
        from vbench import motion_smoothness

        class AscendMotionSmoothness(motion_smoothness.MotionSmoothness):
            def initialization(self):
                self.anchor_resolution = 1024 * 512
                self.anchor_memory = 1500 * 1024**2
                self.anchor_memory_bias = 2500 * 1024**2
                self.vram_avail = torch.npu.get_device_properties(self.device).total_memory
                self.embt = torch.full((1, 1, 1, 1), 0.5, device=self.device)
                self.fp = motion_smoothness.FrameProcess()

        motion_smoothness.MotionSmoothness = AscendMotionSmoothness


def main():
    parser = argparse.ArgumentParser(description="Run VBench-I2V on Ascend")
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dimensions", nargs="+", choices=DIMENSIONS, default=DIMENSIONS)
    parser.add_argument("--full-info", type=Path, default=FULL_INFO, help="Metadata file for an evaluation subset")
    args = parser.parse_args()

    cache = Path(os.environ.setdefault("VBENCH_CACHE_DIR", str(VBENCH.parent / "vbench_i2v_npu/cache/vbench")))
    os.environ.setdefault("TORCH_HOME", str(cache.parent / "torch"))
    sys.path.insert(0, str(VBENCH))
    import torch
    import torch_npu
    from vbench2_beta_i2v import VBenchI2V

    torch.npu.set_device(args.device)
    entries = json.loads(args.full_info.read_text(encoding="utf-8"))
        # Different from standard VBench: here we use input image fed into FramePack-f1 as reference, which may be resized to nearest bucket

    for entry in entries:
        entry["custom_image_path"] = str(args.image_dir.absolute() / entry.pop("image_name"))

    with TemporaryDirectory() as directory:
        full_info = Path(directory) / FULL_INFO.name
        full_info.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        vbench = VBenchI2V(args.device, str(full_info), str(args.output_dir))
        for dimension in args.dimensions:
            adapt_device(dimension, args.device, cache)
            vbench.evaluate(
                videos_path=str(args.videos_dir.absolute()),
                name=dimension,
                dimension_list=[dimension],
                mode="vbench_standard",
                imaging_quality_preprocessing_mode="longer",
            )


if __name__ == "__main__":
    main()
