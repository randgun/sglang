"""Require an idle eight-device allocation using the npu-smi process table."""

import os
import re
import sys


def check_idle(report, visible):
    if "Process memory(MB)" not in report:
        raise ValueError("npu-smi did not return its device process table")
    processes = report.rsplit("Process memory(MB)", 1)[1]
    idle = set(
        map(int, re.findall(r"No running processes found in NPU (\d+)", processes))
    )
    occupied = set(
        map(int, re.findall(r"^\|\s*(\d+)\s*\|\s*\d+\s*\|", processes, re.M))
    )
    if visible:
        selected = tuple(map(int, visible.split(",")))
    else:
        selected = tuple(sorted(idle | occupied))
    if len(selected) != 8 or len(set(selected)) != 8:
        raise ValueError(
            "Select eight device IDs from npu-smi with ASCEND_RT_VISIBLE_DEVICES"
        )
    uncleared = set(selected) - (idle - occupied)
    if uncleared:
        raise ValueError(
            f"npu-smi cannot confirm that devices {sorted(uncleared)} are idle"
        )
    return selected


if __name__ == "__main__":
    try:
        devices = check_idle(
            sys.stdin.read(), os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        )
    except ValueError as exc:
        sys.exit(str(exc))
    print("Idle devices:", ",".join(map(str, devices)))
