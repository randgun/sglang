"""Assign twelve disjoint CPU cores local to each visible NPU."""

import argparse
import os
from pathlib import Path
import re


CORES_PER_RANK = 12
TOPOLOGY_ROW = re.compile(r"^[ \t]*NPU([0-7])[ \t]+.*?[ \t]+([0-9][0-9,-]*)[ \t]*$", re.M)
CPU_RANGE = re.compile(r"(\d+)(?:-(\d+))?")


def parse_mask(spec: str) -> set[int]:
    result = set()
    for segment in spec.split(","):
        match = CPU_RANGE.fullmatch(segment)
        if match is None:
            raise ValueError(f"Invalid CPU mask {spec!r}")
        start, end = int(match[1]), int(match[2] or match[1])
        if end < start:
            raise ValueError(f"CPU range {segment!r} is descending")
        result.update(range(start, end + 1))
    return result


def layout(text: str, allowed: set[int], override: list[str] | None) -> str:
    rows = TOPOLOGY_ROW.findall(text)
    local = {int(rank): parse_mask(spec) for rank, spec in rows}
    if len(rows) != 8 or set(local) != set(range(8)):
        raise ValueError("Expected npu-smi topology with CPU affinity for all eight NPUs")
    if override and len(override) != 8:
        raise ValueError("P8_CPU_LAYOUT needs eight semicolon-separated ranges")
    selected, used = {}, set()
    # Pick first for the NPU with the fewest permitted local CPUs. Keep the
    # emitted layout in device order, independent of the allocation order.
    for rank in sorted(local, key=lambda r: (len(local[r] & allowed), r)):
        available = (local[rank] & allowed) - used
        requested = parse_mask(override[rank]) if override else None
        starts = [min(requested)] if requested is not None else sorted(available)
        for start in starts:
            end = start + CORES_PER_RANK - 1
            group = set(range(start, end + 1))
            if group <= available and (requested is None or requested == group):
                selected[rank] = f"{start}-{end}"
                used.update(group)
                break
        else:
            raise ValueError(
                f"NPU{rank} needs {CORES_PER_RANK} contiguous, unused, local CPUs. "
                f"Available {sorted(available)}"
            )
    return ";".join(selected[rank] for rank in range(8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    args = parser.parse_args()
    masks = os.environ.get("P8_CPU_LAYOUT")
    try:
        ranks = layout(args.topology.read_text(), os.sched_getaffinity(0), masks and masks.split(";"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(ranks)
