"""
Draw a random sample of cases from one split file into a new split directory (the validation sample of the reasoning-effort and output-limit tests).

    python data_processing/sample_split.py --src ~/eval_results_perproject_fullctx/codet5p/0.8/splits/valid.json --out ~/eval_inkling/val150 --n 150 --seed 1234

Writes <out>/splits/test.json (the sampled cases, in the order of the source file) and <out>/valid_indices.json (their positions in the source file), so the run scripts can use <out> as `--split-dir`.
The source is read one case per line, as the encoder writes it; the input is never modified.
"""
import argparse
import json
import random
from pathlib import Path


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").rstrip(",") for line in f if line.strip() not in ("[", "]", "")]


def sample(lines, n, seed):
    """Sorted positions of a random sample of n cases (seed-fixed), and the cases."""
    positions = sorted(random.Random(seed).sample(range(len(lines)), min(n, len(lines))))
    return positions, [lines[i] for i in positions]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="a splits/*.json file with one case per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)
    lines = read_lines(args.src)
    positions, chosen = sample(lines, args.n, args.seed)
    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "splits" / "test.json").write_text("[\n" + ",\n".join(chosen) + "\n]\n", encoding="utf-8")
    (out / "valid_indices.json").write_text(json.dumps(positions))
    print(f"{len(chosen)} of {len(lines)} cases -> {out}")


if __name__ == "__main__":
    main()
