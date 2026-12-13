"""Restore the pinned CANN 9.2 benchmark runtime from its Release ZIP."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REPRO_SHA256 = "7681fff12e57b05693b8fb637b59017f417faff036e3130c4428ab65ef2ac960"
AICPU_DIR = "p27-index-schedule/_aicpu"
AICPU_LIBS = {
    f"{AICPU_DIR}/p27_dense_index_schedule.so",
    f"{AICPU_DIR}/p27_sparse_index_schedule.so",
}
MEGAMOE_LIB = "vendor/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so"


def restore(archive_path, root):
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != REPRO_SHA256:
        raise ValueError(f"Unexpected reproduction ZIP SHA-256: {digest}")

    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        missing = (AICPU_LIBS | {MEGAMOE_LIB}) - names
        if missing:
            raise ValueError(
                f"Reproduction ZIP is missing runtime files: {sorted(missing)}"
            )

        for name in sorted(names):
            if name.startswith("vendor/") and not name.endswith("/"):
                parent = root / "runtime"
            elif name in AICPU_LIBS:
                parent = root
            else:
                continue
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid archive path: {name}")
            destination = parent.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    restore(args.archive, root)
    print(
        f"Restored DeepGEMM in {root / 'runtime/vendor'} and AICPU metadata libraries"
    )


if __name__ == "__main__":
    main()
