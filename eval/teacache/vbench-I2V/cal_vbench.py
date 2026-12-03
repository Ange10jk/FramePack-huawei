import argparse
import json
from pathlib import Path
import sys

from run_vbench_i2v import DIMENSIONS, VBENCH


def main():
    parser = argparse.ArgumentParser(description="Summarize the nine VBench-I2V scores")
    parser.add_argument("--score_dir", type=Path, required=True)
    score_dir = parser.parse_args().score_dir

    sys.path.insert(0, str(VBENCH / "scripts"))
    from cal_i2v_final_score import (
        I2VKEY,
        get_final_score,
        get_i2v_quality_score,
        get_i2v_score,
        get_nomalized_score,
    )

    scores = {}
    for dimension in DIMENSIONS:
        path = score_dir / f"{dimension}_eval_results.json"
        results = json.loads(path.read_text(encoding="utf-8"))
        scores[dimension] = results[dimension][0]

    normalized = get_nomalized_score({I2VKEY[dimension]: score for dimension, score in scores.items()})
    quality = get_i2v_quality_score(normalized)
    i2v = get_i2v_score(normalized)
    summary = {"quality_score": quality, "i2v_score": i2v, "total_score": get_final_score(quality, i2v)}

    (score_dir / "all_results.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    (score_dir / "scaled_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, score in summary.items():
        print(f"{name}: {score:.2%}")


if __name__ == "__main__":
    main()
