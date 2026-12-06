"""bapdiag: queue line on the tiny model (CPU)."""
import json, os, sys
import pytest
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from q import serve_core
from test_h5_tiny import full_ctx


def test_bapdiag(tmp_path, monkeypatch):
    c, _ = full_ctx(tmp_path)
    monkeypatch.setattr(serve_core, "BAPDIAG", [(2e-5, 1e-4, 1), (2e-6, 1e-5, 1)])
    serve_core.run_line("bapdiag:2@gptq+had+bap:g:int4a/128/bf16", c)
    rows = [json.loads(l) for l in open(tmp_path / "bapdiag" / "bapdiag.jsonl")]
    assert len(rows) == 2 * 2 and {r["lr_s"] for r in rows} == {1e-4, 1e-5}
    assert all("held" in r and "train" in r for r in rows)
    assert "ptq_max_layers" not in c
