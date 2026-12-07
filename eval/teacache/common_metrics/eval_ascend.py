"""Evaluate paired MP4s with OpenCV decoding and Ascend NPU metrics."""

import argparse
import sys
from contextlib import contextmanager
from itertools import islice, product
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize


DEFAULT_FRAME_BATCH_SIZE = 32
DEFAULT_DEPS_DIR = Path(__file__).resolve().with_name("ascend_test_deps.9HZO8Puj")


@contextmanager
def open_video(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open {path}.")

        def rgb_frames():
            while True:
                ok, bgr = capture.read()
                if not ok:
                    return
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        yield rgb_frames()
    finally:
        capture.release()


def align_reference(frames, height, width):
    ref_height, ref_width = frames.shape[1:3]
    if (ref_height, ref_width) == (height, width):
        return frames
    if ref_height < height or ref_width < width:
        # Match the original batch evaluator's resize before its center crop.
        new_height = max(height, int(height * (ref_height / ref_width)))
        new_width = max(width, int(width * (ref_width / ref_height)))
        chw = torch.from_numpy(frames).permute(0, 3, 1, 2)
        frames = resize(chw, [new_height, new_width]).permute(0, 2, 3, 1).numpy()
        ref_height, ref_width = frames.shape[1:3]
    top = (ref_height - height) // 2
    left = (ref_width - width) // 2
    return frames[:, top:top + height, left:left + width]


def frame_batches(reference, generated, batch_size, align):
    with open_video(reference) as ref_frames, open_video(generated) as gen_frames:
        while generated_batch := list(islice(gen_frames, batch_size)):
            reference_batch = list(islice(ref_frames, len(generated_batch)))
            if len(reference_batch) != len(generated_batch):
                raise ValueError(f"Reference video is shorter than generated video: {reference} / {generated}.")

            a = np.stack(reference_batch)
            b = np.stack(generated_batch)
            if align:
                a = align_reference(a, *b.shape[1:3])
            if a.shape != b.shape:
                raise ValueError(f"Video frame shapes differ: {reference} {a.shape[1:]} / {generated} {b.shape[1:]}.")
            yield a, b

        if not align and next(ref_frames, None) is not None:
            raise ValueError(f"Reference and generated video durations differ: {reference} / {generated}.")


class AscendMetrics:
    def __init__(self, device, deps_dir):
        import torch_npu  # Registers the NPU backend before resolving the device.

        if not (deps_dir / "packages").is_dir() or not (deps_dir / "torch" / "hub").is_dir():
            raise ValueError(f"Expected packages and torch/hub under {deps_dir}.")
        sys.path.insert(0, str(deps_dir / "packages"))
        torch.hub.set_dir(str(deps_dir / "torch" / "hub"))

        import lpips

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("Use an explicit NPU device such as npu:0.")
        torch.npu.set_device(self.device)
        # Keep the FP32 convolution precision used in the metric validation.
        torch.npu.conv.allow_hf32 = False
        self.lpips = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval().to(self.device)

        gaussian = cv2.getGaussianKernel(11, 1.5)
        window = torch.tensor(gaussian @ gaussian.T, dtype=torch.float32).reshape(1, 1, 11, 11)
        self.window = window.repeat(15, 1, 1, 1).to(self.device)

    @torch.inference_mode()
    def score_batch(self, reference, generated):
        packed = torch.from_numpy(np.stack((reference, generated))).permute(0, 1, 4, 2, 3).contiguous()
        a, b = (packed.to(self.device).float() / 255.0).unbind(0)

        mse = (a - b).square().mean(dim=(1, 2, 3))
        psnr = torch.where(mse < 1e-10, 100.0, -10 * mse.clamp_min(1e-10).log10())

        # No padding matches the 5-pixel border crop in the original SSIM.
        moments = torch.cat((a, b, a.square(), b.square(), a * b), dim=1)
        u_a, u_b, e_a2, e_b2, e_ab = F.conv2d(moments, self.window, groups=15).chunk(5, dim=1)
        u_a2, u_b2, u_ab = u_a.square(), u_b.square(), u_a * u_b
        var_a, var_b, cov_ab = e_a2 - u_a2, e_b2 - u_b2, e_ab - u_ab
        ssim_map = ((2 * u_ab + 0.01**2) * (2 * cov_ab + 0.03**2)) / (
            (u_a2 + u_b2 + 0.01**2) * (var_a + var_b + 0.03**2)
        )
        ssim = ssim_map.mean(dim=(1, 2, 3))

        lpips = self.lpips(a * 2 - 1, b * 2 - 1).mean(dim=(1, 2, 3))
        return torch.stack((lpips, psnr, ssim), dim=1).cpu().numpy()

    def score_video(self, reference, generated, batch_size, align):
        total = np.zeros(3, dtype=np.float64)
        count = 0
        for a, b in frame_batches(reference, generated, batch_size, align):
            scores = self.score_batch(a, b)
            total += scores.sum(axis=0, dtype=np.float64)
            count += len(scores)
        if count == 0:
            raise ValueError(f"No frames decoded from {generated}.")
        return total / count


def mp4_names(directory):
    return [path.name for path in directory.iterdir() if path.is_file() and path.suffix == ".mp4"]


def evaluation_inputs(args):
    if args.gt_video_dirs is not None:
        references, generated = args.gt_video_dirs, args.gen_video_dirs
        names = sorted(mp4_names(references[0]))
        for directory in references + generated:
            if sorted(mp4_names(directory)) != names:
                raise ValueError(f"Video IDs in {directory} do not match {references[0]}.")
        pairs = [(a, b) for a, b in product(references, generated) if a.resolve() != b.resolve()]
        return pairs, names

    reference, generated = args.gt_video_dir, args.generated_video_dir
    names = mp4_names(generated)
    missing = next((name for name in names if not (reference / name).is_file()), None)
    if missing:
        raise ValueError(f"Matching reference video {reference / missing} was not found.")
    return [(reference, generated)], names


def evaluate_directory_pair(metrics, reference, generated, names, frame_batch_size, align):
    # Keep the original equal weighting of video groups, including the last group.
    group_size = 8 if align else 16
    group_means = []
    for start in range(0, len(names), group_size):
        group = names[start:start + group_size]
        video_scores = [
            metrics.score_video(reference / name, generated / name, frame_batch_size, align)
            for name in group
        ]
        group_means.append(np.mean(video_scores, axis=0))
        print(f"Processed {start + len(group)}/{len(names)} pairs: {reference} -> {generated}", flush=True)
    lpips, psnr, ssim = np.mean(group_means, axis=0)
    return f"lpips: {lpips:.4f}, psnr: {psnr:.4f}, ssim: {ssim:.4f}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--gt_video_dir", type=Path)
    reference.add_argument("--gt_video_dirs", type=Path, nargs="+")
    generated = parser.add_mutually_exclusive_group(required=True)
    generated.add_argument("--generated_video_dir", type=Path)
    generated.add_argument("--gen_video_dirs", type=Path, nargs="+")
    parser.add_argument("--device", default="npu:0", help="NPU index visible in this container (default: %(default)s)")
    parser.add_argument("--frame-batch-size", type=int, default=DEFAULT_FRAME_BATCH_SIZE,
                        help="number of frame pairs per NPU batch (default: %(default)s)")
    parser.add_argument("--deps-dir", type=Path, default=DEFAULT_DEPS_DIR,
                        help="directory containing the LPIPS packages and torch/hub weights")
    parser.add_argument("--output", type=Path, help="new result text file (default: <generated_dir>.txt or batch_eval.txt)")
    args = parser.parse_args()
    if (args.gt_video_dirs is None) != (args.gen_video_dirs is None):
        parser.error("Use --gt_video_dir with --generated_video_dir, or --gt_video_dirs with --gen_video_dirs.")
    if args.frame_batch_size < 1:
        parser.error("--frame-batch-size must be positive.")
    return args


def main():
    args = parse_args()
    align = args.gt_video_dirs is not None
    output = args.output or Path("batch_eval.txt" if align else f"{args.generated_video_dir.name}.txt")
    if output.exists():
        raise FileExistsError(f"Result file already exists: {output}. Choose a new --output path.")

    pairs, names = evaluation_inputs(args)
    if not names or not pairs:
        raise ValueError("No matching MP4 video pairs to evaluate.")

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    metrics = AscendMetrics(args.device, args.deps_dir)
    print(f"OpenCV decoding, {args.device}, {args.frame_batch_size} frame pairs per batch", flush=True)

    lines = []
    for reference, generated in pairs:
        scores = evaluate_directory_pair(metrics, reference, generated, names, args.frame_batch_size, align)
        lines.append(f"gt: {reference} -> gen: {generated}, {scores}" if align else scores)
    result = "\n".join(lines)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(result + "\n")
    print(result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

