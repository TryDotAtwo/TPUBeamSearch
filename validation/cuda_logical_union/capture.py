"""Capture or replay the pinned one-GPU CUDA inputs and outputs.

From the checkout root, run validation/cuda_logical_union/build.cmd, then
python validation/cuda_logical_union/capture.py --verify. Use --write to
record a fresh fixture. All fields under each case's cuda key come from the
native executable, including the independent pressure and final histograms.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
DONOR = ROOT / ".local/MultiGPUBeamSearch-upstream"
PIN = "0eafb19369262a7d254058a0b4839bea7dfa3334"
FIXTURE = ROOT / "tests/fixtures/cuda_logical_union/one_rank.json"
MASK = (1 << 32) - 1


def row(hash_lo, score, parent, route, hash_hi=0):
    return [hash_lo & MASK, hash_lo >> 32, hash_hi & MASK, hash_hi >> 32,
            parent & MASK, parent >> 32, score, route]


def inputs():
    high64 = (1 << 64) - 1
    return [
        ("equal_score_parent_and_route", 5, [
            row(0, 12, 345, 7, 1 << 32),
            row(1 << 32, 257, 42, 9),
            row(MASK, 257, 5 << 32, 0),
            row(high64, 257, 95, 8, high64),
            row(0, 510, 2, 1, MASK),
            row(1 << 32, 258, 0, 0),  # Within-A duplicate before Stream 4.
        ], [
            row(MASK, 257, (4 << 32) | MASK, 23),
            row(0, 257, 0, 0, 1 << 32),
            row(1 << 32, 257, 42, 1),
            row(0, 19, 3, 0, MASK),
            row(0, 12, 500, 6, MASK),  # Within-B duplicate.
            row(0, 0, 17, 4),
        ]),
        ("cross_bank_duplicate_changes_cutoff", 2,
         [row(1, 1, 5, 1), row(2, 2, 7, 2)], [row(1, 1, 3, 7)]),
        ("crossing_cdfs", 3,
         [row(10, 0, 1, 1), row(30, 257, 3, 3), row(50, 258, 5, 5)],
         [row(20, 1, 2, 2), row(40, 1, 4, 4), row(60, 258, 6, 6)]),
        ("only_b_underfilled", 6, [],
         [row(high64, 307200, high64, 23, high64), row(0, 256, 1, 1)]),
        ("empty", 4, [], []),
        ("spill_to_second_bank", 129, [row(2*i, 1, i, i % 24) for i in range(65)],
         [row(2*i+1, 1, i, i % 24) for i in range(65)]),
    ]


def output(args):
    return subprocess.check_output(args, text=True).strip()


def native_case(executable, name, beam, a, b):
    lines = [f"{beam} {len(a)} {len(b)}"]
    lines.extend(" ".join(map(str, words)) for words in (*a, *b))
    run = subprocess.run([str(executable)], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"{name}: CUDA exit {run.returncode}: {run.stderr}")
    measured = json.loads(run.stdout)
    if measured["pressure_hist"] != measured["final_hist"]:
        raise RuntimeError(f"{name}: exact read-only bank histogram differs from final histogram")
    return {"name": name, "beam": beam, "raw_a": a, "raw_b": b, "cuda": measured}


def format_fixture(report):
    # Keep each eight-word CandidateMeta on one line in the diff.
    return re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]",
                  lambda m: "[" + ", ".join(re.findall(r"\d+", m[1])) + "]",
                  json.dumps(report, indent=2)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--oracle", type=Path, default=ROOT / ".local/cuda_union_20261106/oracle.exe")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()
    binary = args.oracle.resolve()
    git = ["git", "-C", str(DONOR)]
    if output([*git, "rev-parse", "HEAD"]) != PIN:
        raise RuntimeError(f"expected donor {PIN}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "cuda", "src"], check=True)
    cases = [native_case(binary, *data) for data in inputs()]
    if args.verify:
        saved = json.loads(args.fixture.read_text(encoding="utf-8"))
        if saved["donor_commit"] != PIN or saved["cases"] != cases:
            raise RuntimeError(f"CUDA capture differs from {args.fixture}")
    else:
        report = {
            "donor": "https://github.com/TryDotAtwo/MultiGPUBeamSearch",
            "donor_commit": PIN,
            "capacity_per_physical_bank": 128,
            "score_bin_count": 307201,
            "candidate_words": ["hash.lo.low", "hash.lo.high", "hash.hi.low", "hash.hi.high",
                                "parent.low", "parent.high", "score_key", "route_packed"],
            "runtime": {
                "gpu_driver_sm": output(["nvidia-smi", "--id=0", "--query-gpu=name,driver_version,compute_cap",
                                          "--format=csv,noheader"]),
                "nvcc": output(["nvcc", "--version"]).splitlines()[-2],
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "collectives": "Uncalled. Windows NCCL header aborts on every collective entry.",
            },
            "cases": cases,
        }
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.fixture.parent) as staging:
            pending = Path(staging) / args.fixture.name
            pending.write_text(format_fixture(report), encoding="utf-8")
            pending.replace(args.fixture)
    for case in cases:
        d = case["cuda"]
        print(f"{case['name']}: physical={len(d['a'])}+{len(d['b'])}, union={len(d['union'])}, "
              f"online={d['online_threshold']}, final={d['threshold']}, selected={len(d['selected'])}")


if __name__ == "__main__":
    main()
