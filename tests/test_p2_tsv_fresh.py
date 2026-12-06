"""The committed Part 2 TSVs must equal what the README's analysis commands write now."""
import filecmp, os, subprocess, sys
import pytest

pytest.importorskip("numpy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
P1, P21, P24, QAT = (os.path.join(RAW, d) for d in
                     ("v5e-p1-2026-12-05", "v5e-p2-1-2026-12-06", "v5e-p2-4-2026-12-06", "v5e-p2-1-qat-2026-12-06"))
CMDS = [  # (script, args after the output dir or with it, TSVs it writes)
    ("analyze_p2_4.py", lambda o: [o, P21, P24], ["p2_4_arms.tsv", "p2_4_verdict.tsv", "p2_4_story.tsv", "p2_4_mmlu_pairs.tsv"]),
    ("analyze_p2_8.py", lambda o: [o, P21, P24], ["p2_8_power.tsv"]),
    ("analyze_p2_5.py", lambda o: [P24, o], ["p2_5.tsv", "p2_5_layers.tsv", "p2_5_nll.tsv"]),
    ("analyze_p2_extra.py", lambda o: [o, P1, P24, QAT], ["p2_4_extra.tsv"]),
]


@pytest.mark.skipif(not os.path.isdir(P24), reason="raw results not present")
@pytest.mark.parametrize("script,args,outs", CMDS, ids=[c[0] for c in CMDS])
def test_tsv_fresh(tmp_path, script, args, outs):
    o = str(tmp_path)
    if script in ("analyze_p2_4.py", "analyze_p2_8.py"):  # these read earlier P2 TSVs from the out dir
        import shutil
        for f in os.listdir(os.path.join(ROOT, "results", "p2")):
            if f.endswith(".tsv"):
                shutil.copy(os.path.join(ROOT, "results", "p2", f), o)
        for f in outs:
            os.remove(os.path.join(o, f))
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args(o)], check=True,
                   capture_output=True)
    for f in outs:
        assert filecmp.cmp(os.path.join(o, f), os.path.join(ROOT, "results", "p2", f), shallow=False), f
