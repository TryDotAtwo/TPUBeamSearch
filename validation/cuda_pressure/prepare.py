"""Stage verbatim, rank-local host decisions which the donor nests in dispatcher.cu."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DONOR = ROOT / ".local/MultiGPUBeamSearch-upstream"
BUILD = ROOT / ".local/cuda_pressure_0eafb19"
PIN = "0eafb19369262a7d254058a0b4839bea7dfa3334"


def prepare():
    git = ["git", "-C", str(DONOR)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise RuntimeError(f"expected donor {PIN}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "cuda", "src", "tests"], check=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    dispatcher = (DONOR / "cuda/dispatcher.cu").read_text(encoding="utf-8")
    memory = (DONOR / "cuda/static_memory.cu").read_text(encoding="utf-8")
    segments = {
        "room": (dispatcher, "    const auto stream3_has_writable_buffer =", "\n    };"),
        "reserve": (dispatcher, "    const auto reserve_stream3_round =", "\n    };"),
        "due": (dispatcher, "    const auto periodic_threshold_due =", "\n    };"),
        "request": (dispatcher, "        const std::uint32_t local_request =\n"
                    "            force_local_request", ";"),
        "slots": (memory, "    plan.stream3_count = config.stream3_batch_candidates;",
                  "1'000'000ULL);"),
        "check_send": (dispatcher, "            if (host_send_offset[plan.config.world_size] >",
                       "\n            }"),
        "check_recv": (dispatcher, "        std::uint64_t recv_total_64 = 0;\n"
                       "        host_recv_offset[0] = 0;", '" scale_ppm=" + std::to_string(plan.config.stream5_recv_capacity_scale_ppm));\n        }'),
    }
    for name, (source, start, end) in segments.items():
        if source.count(start) != 1:
            raise RuntimeError(f"expected one {name} block")
        first = source.index(start)
        last = source.index(end, first + len(start)) + len(end)
        (BUILD / (name + ".inc")).write_text(source[first:last] + "\n", encoding="ascii")


if __name__ == "__main__":
    prepare()
