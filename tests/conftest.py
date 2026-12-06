# pyproject.toml points pytest's --basetemp at .cache/pytest; a fresh clone has no .cache/ yet.
import glob, importlib.util, os
from pathlib import Path

Path(__file__).resolve().parent.parent.joinpath(".cache").mkdir(exist_ok=True)

collect_ignore = []
if importlib.util.find_spec("jax") is None:
    here = os.path.dirname(__file__)
    for f in sorted(glob.glob(os.path.join(here, "test_*.py"))):
        if "import jax" in open(f).read():
            collect_ignore.append(os.path.basename(f))
