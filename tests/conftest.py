# pyproject.toml points pytest's --basetemp at .cache/pytest; a fresh clone has no .cache/ yet.
from pathlib import Path

Path(__file__).resolve().parent.parent.joinpath(".cache").mkdir(exist_ok=True)
