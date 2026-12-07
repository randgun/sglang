"""Load this checkout's kernel without importing the complete SGLang runtime."""
import importlib.util
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
OPERATOR_PATH = REPO_ROOT / "python/sglang/srt/hardware_backend/npu/attention/cannbot/mega_recurrent_kda.py"
MODULE_NAME = "_sglang_cannbot_megakda"


def load_operator():
    path = Path(os.environ.get("SGLANG_MEGAKDA_MODULE") or OPERATOR_PATH).resolve()
    if MODULE_NAME in sys.modules:
        module = sys.modules[MODULE_NAME]
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("MegaKDA already loaded from a different path")
        return module
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(MODULE_NAME, None)
        raise
    return module
