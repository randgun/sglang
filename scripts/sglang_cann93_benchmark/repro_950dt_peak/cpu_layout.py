"""Assign twelve disjoint CPU cores local to each visible NPU."""

import argparse
import os
from pathlib import Path
import re


def cpus(spec):
    result = set()
    for segment in spec.split(","):
        limits = list(map(int, segment.split("-")))
        result.update(range(limits[0], limits[-1] + 1))
    return result


def layout(text, allowed, override):
    local = {
        int(rank): cpus(spec)
        for rank, spec in re.findall(
            r"^\s*NPU([0-7])[^\n]*?\s+([0-9][0-9,-]*)[ \t]*$", text, re.M
        )
    }
    if set(local) != set(range(8)):
        raise ValueError("Expected npu-smi topology with CPU affinity for all eight NPUs")
    if override and len(override) != 8:
        raise ValueError("P8_CPU_LAYOUT needs eight semicolon-separated ranges")
    selected, used = {}, set()
    for rank in sorted(local, key=lambda r: (len(local[r] & allowed), r)):
        available = (local[rank] & allowed) - used
        starts = [min(cpus(override[rank]))] if override else sorted(available)
        for start in starts:
            match = set(range(start, start + 12))
            if match <= available and (not override or cpus(override[rank]) == match):
                selected[rank] = f"{start}-{start + 11}"
                used.update(match)
                break
        else:
            raise ValueError(f"NPU{rank} needs twelve unused, contiguous, local CPUs")
    return ";".join(selected[rank] for rank in range(8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    args = parser.parse_args()
    masks = os.environ.get("P8_CPU_LAYOUT")
    print(layout(args.topology.read_text(), os.sched_getaffinity(0), masks and masks.split(";")))
