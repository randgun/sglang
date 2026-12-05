"""Install the single-batch scheduler optimization on the two real QLI metadata modules."""

from importlib import import_module
from pathlib import Path
import json
import sys
import torch


def install(out, rank):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "p27-index-schedule"))
    stats = {}

    def hook(kind):
        target = (
            "quant_"
            + ("sparse_" if kind == "sparse" else "")
            + "lightning_indexer_metadata"
        )
        m = import_module("sgl_kernel_npu.implementation.cannbot-dsl.indexer." + target)
        candidate = import_module("named_" + kind)
        native = m.build_metadata
        assert m.compiled_metadata()[1].name != candidate.compiled_metadata()[1].name
        counts = stats[kind] = {}

        def run(*args, **kw):
            if kw["batch"] != 1:
                return native(*args, **kw)
            signature = tuple(
                kw.get(k)
                for k in (
                    "query_rows",
                    "ratio",
                    "sparse",
                    "max_tasks",
                    "capacity",
                    "mask",
                    "ld",
                )
            )
            key = str((signature, args[0].shape))
            val = counts.setdefault(key, dict(calls=0, checks=0))
            y = candidate.build_metadata(*args, **kw)
            if val["checks"] < 2:
                ref = native(*args, **kw)
                if ref.shape != (1024,) or not torch.equal(ref, y):
                    raise RuntimeError(f"Nonidentical {kind} scheduler layout: {key}")
                val["checks"] += 1
            val["calls"] += 1
            return y

        m.build_metadata = run

    for kind in ("dense", "sparse"):
        hook(kind)

    def report():
        assert (
            stats["dense"] and max(v["calls"] for v in stats["dense"].values()) >= 23
        ), stats
        (Path(out) / f"index-meta-{rank}.json").write_text(json.dumps(stats, indent=2))

    return report
