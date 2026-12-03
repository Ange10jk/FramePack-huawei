import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


VBENCH = Path(__file__).resolve().parents[4] / "VBench"
FULL_INFO = Path(__file__).with_name("vbench2_i2v_full_info.json")
DIMENSIONS = [
    "i2v_subject",
    "i2v_background",
    "camera_motion",
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]


def main():
    parser = argparse.ArgumentParser(description="Run VBench-I2V on generated FramePack videos")
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(VBENCH))
    from vbench2_beta_i2v import VBenchI2V

    entries = json.loads(FULL_INFO.read_text(encoding="utf-8"))
    image_dir = args.image_dir.absolute()
    for entry in entries:
        # Use the generation reference instead of the upstream default crop.
        entry["custom_image_path"] = str(image_dir / entry.pop("image_name"))

    with TemporaryDirectory() as directory:
        full_info = Path(directory) / FULL_INFO.name
        full_info.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        vbench = VBenchI2V("cuda", str(full_info), str(args.output_dir))
        for dimension in DIMENSIONS:
            vbench.evaluate(
                videos_path=str(args.videos_dir.absolute()),
                name=dimension,
                dimension_list=[dimension],
                mode="vbench_standard",
                imaging_quality_preprocessing_mode="longer",
            )


if __name__ == "__main__":
    main()
