"""Capture/replay local pressure primitives and host checks. No NCCL exchange.

Build with validation/cuda_pressure/build.cmd. Run this script with --verify
to replay. --write records the native results for the specified peer-agreed
request. Input metadata words follow the cuda_logical_union fixture.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from prepare import BUILD, PIN, ROOT, prepare


FIXTURE = ROOT / "tests/fixtures/cuda_pressure/one_rank.json"
MAX = (1 << 32) - 1


def row(key, score, parent=None, route=0):
    return [key, 0, 0, 0, key if parent is None else parent, 0, score, route]


def cases():
    pressure = {}

    def p(name, *, clean_a=(), clean_b=(), dirty_a=(), dirty_b=(), batch=42,
          beam=3, prior=MAX, initialized=0, jobs=0, agreed=2, tail=0):
        pressure[name] = dict(batch=batch, ppm=2_000_000, beam=beam, prior=prior,
                              initialized=initialized, jobs=jobs, agreed=agreed, tail=tail,
                              clean_a=list(clean_a), dirty_a=list(dirty_a),
                              clean_b=list(clean_b), dirty_b=list(dirty_b))

    a = [row(1,0), row(2,257), row(3,258)]
    b = [row(1,258), row(4,1), row(5,1), row(6,258)]
    p("crossing_admits", dirty_a=[*a,row(1,100,10)], dirty_b=b)
    p("ties_cannot_reserve", dirty_a=[row(i,1) for i in range(4)],
      dirty_b=[row(i,1) for i in range(3,7)], beam=2)
    p("empty_bank_cannot_fit_bound", batch=43)
    duplicates_a = [row(1,3,15),row(1,3,8),row(1,3,8,2),row(1,9)]
    duplicates_b = [row(1,1),row(1,1,8),row(1,1,9),row(1,9)]
    p("underfull_uninitialized", dirty_a=duplicates_a, dirty_b=duplicates_b, beam=12)
    p("underfull_initialized", dirty_a=duplicates_a, dirty_b=duplicates_b, beam=12,
      prior=5, initialized=1)
    p("peer_requests_pressure", clean_a=a, clean_b=b, batch=16)
    p("no_request_same_slots", clean_a=a, clean_b=b, dirty_a=[row(17,0)],
      batch=16, agreed=0)
    p("periodic_excludes_dirty", clean_a=a, clean_b=b, dirty_a=[row(17,0)],
      batch=16, jobs=2, agreed=1)
    p("periodic_keeps_lower_prior", clean_a=a, clean_b=b, dirty_a=[row(17,0)],
      batch=16, prior=7, initialized=1, jobs=2, agreed=1)
    p("forced_nonpressure_refresh", clean_a=a, clean_b=b, batch=16,
      jobs=1, agreed=1, tail=1)

    queue = {}
    for name, dirty, busy, force in [
        ("sibling_exactly_R", [45,44], [0,0], 0),
        ("only_other_sibling_has_room", [44,45], [0,0], 0),
        ("both_siblings_short", [45,45], [0,0], 0),
        ("force_dirty_ignores_R", [45,45], [0,0], 1),
        ("busy_mutes_whole_pair", [45,44], [1,0], 1),
    ]:
        queue[name] = dict(batch=42, trigger=2, reserve=84, force_dirty=force, force_clean=0,
                           current=0, clean=[0,0], dirty=dirty, processing=busy)
    collect = {}
    for name, incoming, busy in [
        ("one_bank_exactly_fits", 4, [0,0]), ("two_partials_fatal", 5, [0,0]),
        ("busy_largest_bank_fatal", 4, [0,1]),
    ]:
        collect[name] = dict(incoming=incoming, current=0, clean=[125,124],
                             dirty=[0,0], processing=busy)
    bounds = {}
    for name, ppm, sent, received in [
        ("exact_slots", 2_000_000,42,[0,42,42,0]), ("send_over",2_000_000,43,[0,42,42,0]),
        ("recv_over",2_000_000,42,[0,42,42,1]), ("recv_offset_u32_over",2_000_000,0,[0,MAX,1,0]),
        ("receive_floor",900_000,42,[0,40,2,0]), ("receive_round_up",1_010_000,42,[0,40,3,0]),
    ]:
        bounds[name] = dict(batch=42,ppm=ppm,sent=sent,received=received)
    return dict(pressure=pressure, queue=queue, collect=collect, bounds=bounds)


def wire(group, c):
    if group == "pressure":
        data = [c[k] for k in ("batch","ppm","beam","prior","initialized","jobs","agreed","tail")]
        data += [len(c[k]) for k in ("clean_a","clean_b","dirty_a","dirty_b")]
        for k in ("clean_a","dirty_a","clean_b","dirty_b"):
            data.extend(word for row in c[k] for word in row)
    elif group == "queue":
        data = [c[k] for k in ("batch","trigger","reserve","force_dirty","force_clean","current")]
        data += c["clean"] + c["dirty"] + c["processing"]
    elif group == "collect":
        data = [c["incoming"],c["current"],*c["clean"],*c["dirty"],*c["processing"]]
    else:
        data = [c["batch"],c["ppm"],c["sent"],len(c["received"]),*c["received"]]
    return " ".join([group, *map(str,data)]) + "\n"


def observe(binary, group, case, data):
    result = subprocess.run([str(binary)], input=wire(group,data), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{group}/{case}: exit {result.returncode}: {result.stderr}")
    fields = {}
    for line in result.stdout.splitlines():
        key, *numbers = line.split()
        values = list(map(int, numbers))
        width = 8 if key.endswith("_rows") else 2 if key.endswith("_hist") else 0
        if key in fields or (width and len(values) % width):
            raise RuntimeError(f"bad native output for {group}/{case}: {key}")
        fields[key] = [values[i:i+width] for i in range(0,len(values),width)] if width else values
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--verify", action="store_true")
    op.add_argument("--write", action="store_true")
    parser.add_argument("--oracle", type=Path, default=BUILD / "pressure.exe")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()
    prepare()
    output = {}
    for group, inputs in cases().items():
        output[group] = []
        for name, params in inputs.items():
            native = observe(args.oracle.resolve(), group, name, params)
            output[group].append(dict(name=name,input=params,cuda=native))
            print(group, name, native.get("admission", native.get("ready", native.get("fatal", native.get("status")))),
                  native.get("threshold", ""))
    if args.verify:
        saved = json.loads(args.fixture.read_text(encoding="utf-8"))
        if saved["donor_commit"] != PIN or saved["cases"] != output:
            raise RuntimeError("native pressure evidence differs")
        return
    report = {
        "donor_commit": PIN,
        "capacity_per_physical_bank": 128,
        "score_bin_count": 307201,
        "gpu_driver_sm": subprocess.check_output(
            ["nvidia-smi","--id=0","--query-gpu=name,driver_version,compute_cap","--format=csv,noheader"],
            text=True).strip(),
        "binary_sha256": hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
        "scope": "Local CUDA kernels and verbatim rank-local dispatcher decisions. The agreed request "
                 "and incoming metadata are fixture inputs. No peer or NCCL transport executes.",
        "fields": {
            "admission": ["reserved","rejected_before_launch","room_after"],
            "pressure_counts": ["clean_a","clean_b","dirty_a","dirty_b"],
            "threshold": ["cutoff","initialized","active_slot"],
            "bounds_status": ["ok","send_over","recv_over","uint32_offset_over"],
        },
        "cases": output,
    }
    document = re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]",
                      lambda m: "["+", ".join(re.findall(r"\d+",m[1]))+"]", json.dumps(report,indent=2))
    args.fixture.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.fixture.parent) as staging:
        pending = Path(staging)/args.fixture.name
        pending.write_text(document+"\n",encoding="utf-8")
        pending.replace(args.fixture)


if __name__ == "__main__":
    main()
