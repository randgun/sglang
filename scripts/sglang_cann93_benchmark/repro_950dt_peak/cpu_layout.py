"""Assign twelve disjoint CPU cores local to each visible NPU."""

import argparse
import os
from pathlib import Path
import re
import sys


CORES_PER_RANK = 12
TOPOLOGY_ROW = re.compile(r"^[ \t]*NPU(\d+)[ \t]+.*?[ \t]+([0-9][0-9,-]*)[ \t]*$", re.M)
CPU_RANGE = re.compile(r"(\d+)(?:-(\d+))?")


def parse_mask(spec: str) -> set[int]:
    result = set()
    for segment in spec.split(","):
        match = CPU_RANGE.fullmatch(segment.strip())
        if match is None:
            raise ValueError(f"Invalid CPU mask {spec!r}")
        start, end = int(match[1]), int(match[2] or match[1])
        if end < start:
            raise ValueError(f"CPU range {segment!r} is descending")
        result.update(range(start, end + 1))
    return result


def parse_visible_devices(spec: str | None) -> list[int]:
    if not spec:
        return list(range(8))
    devices = [int(item.strip()) for item in spec.split(",") if item.strip()]
    if len(devices) != 8 or len(set(devices)) != 8:
        raise ValueError(f"Expected eight distinct NPU IDs in ASCEND_RT_VISIBLE_DEVICES, got {spec!r}")
    return devices


def validate_override(override: list[str], allowed: set[int]) -> str:
    if len(override) != 8:
        raise ValueError("P8_CPU_LAYOUT needs eight semicolon-separated ranges")
    used: set[int] = set()
    cleaned: list[str] = []
    for idx, raw in enumerate(override):
        spec = raw.strip()
        cpus = parse_mask(spec)
        if not cpus:
            raise ValueError(f"Empty CPU range for rank {idx} in P8_CPU_LAYOUT")
        overlap = cpus & used
        if overlap:
            raise ValueError(f"Rank {idx} overlaps earlier P8_CPU_LAYOUT CPUs: {sorted(overlap)}")
        outside = cpus - allowed
        if outside:
            print(
                f"WARNING: P8_CPU_LAYOUT rank {idx} ({spec}) includes CPUs outside current affinity: {sorted(outside)}",
                file=sys.stderr,
            )
        used.update(cpus)
        cleaned.append(spec)
    return ";".join(cleaned)


def layout(
    text: str,
    allowed: set[int],
    override: list[str] | None,
    devices: list[int] | None = None,
    strict: bool = False,
) -> str:
    target_devices = devices if devices is not None else list(range(8))
    rows = TOPOLOGY_ROW.findall(text)
    local = {int(npu_id): parse_mask(spec) for npu_id, spec in rows}

    if override is not None and not strict:
        # Respect explicit user-provided P8_CPU_LAYOUT even when npu-smi topo is
        # unavailable, reports N/A, or the container uses a custom NUMA/core count.
        validated = validate_override(override, allowed)
        if all(dev in local for dev in target_devices):
            for idx, (dev, spec) in enumerate(zip(target_devices, override)):
                cpus = parse_mask(spec)
                if not cpus <= local[dev]:
                    print(
                        f"WARNING: P8_CPU_LAYOUT rank {idx} (NPU{dev}: {spec}) is not strictly within local topo CPUs.",
                        file=sys.stderr,
                    )
        return validated

    missing = [dev for dev in target_devices if dev not in local]
    if missing:
        raise ValueError(
            f"Expected npu-smi topology with CPU affinity for NPUs {target_devices}, missing {missing}. "
            "Set P8_CPU_LAYOUT explicitly to bypass topology detection."
        )
    if override and len(override) != 8:
        raise ValueError("P8_CPU_LAYOUT needs eight semicolon-separated ranges")

    selected: dict[int, str] = {}
    used: set[int] = set()
    # Pick first for the NPU with the fewest permitted local CPUs. Emit in device order.
    for idx in sorted(range(8), key=lambda i: (len(local[target_devices[i]] & allowed), i)):
        dev = target_devices[idx]
        available = (local[dev] & allowed) - used
        requested = parse_mask(override[idx]) if override else None
        starts = [min(requested)] if requested is not None else sorted(available)
        for start in starts:
            end = start + CORES_PER_RANK - 1
            group = set(range(start, end + 1))
            if group <= available and (requested is None or requested == group):
                selected[idx] = f"{start}-{end}"
                used.update(group)
                break
        else:
            raise ValueError(
                f"NPU{dev} needs {CORES_PER_RANK} contiguous, unused, local CPUs. "
                f"Available {sorted(available)}"
            )
    return ";".join(selected[idx] for idx in range(8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    args = parser.parse_args()
    masks = os.environ.get("P8_CPU_LAYOUT")
    strict = os.environ.get("REPRO_STRICT") == "1"
    try:
        devices = parse_visible_devices(os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
        topo_text = args.topology.read_text(encoding="utf-8", errors="replace") if args.topology.is_file() else ""
        ranks = layout(
            topo_text,
            os.sched_getaffinity(0),
            masks.split(";") if masks else None,
            devices=devices,
            strict=strict,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(ranks)
