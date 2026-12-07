"""Part 3 cover, round 3 (owner 2026-12-07: drop the chip-package direction, three new designs).
Plates for the photoreal design only; the meaning (the thread's light and the cloth it becomes) is
drawn in code by analysis/cover_p3r3.py. Same call and pricing as analysis/cover_ai_p3.py; this round
has its own ledger and budget (USD 0.60).

    python analysis/cover_ai_p3r3.py VARIANT [VARIANT ...]     # variants: loom, loom2
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cover_ai_p3 as m  # noqa: E402

m.LEDGER = m.OUT / "ledger-p3-r3.jsonl"
m.BUDGET = 0.60
m.PROMPTS.update({
    "loom": "Moody fine-art studio photograph of the weaving area of a large dark wooden floor loom, seen "
            "from the front at a slight angle, 16:9. Hundreds of fine pale warp threads run vertically and "
            "taut across the right half of the frame, evenly spaced like strings of a harp; below a straight "
            "horizontal weaving line the warp is already woven into a short band of plain undyed grey cloth. "
            "The left half of the frame is calm dark empty space with the smooth wooden breast beam running "
            "across. Cool blue-grey light from the top left, deep shadows, slate blue background, shallow "
            "depth of field, minimal and elegant." + m.NOTEXT,
    "loom2": "Close-up photograph of taut vertical warp threads on a dark wooden tapestry loom, 16:9. The "
             "fine pale threads fill the right two thirds of the frame and catch a cool rim light; at the "
             "bottom right a few rows of plain grey cloth have been woven, ending at a straight weaving line. "
             "The left third is soft dark blue out-of-focus space. Low key, cool slate and navy palette, "
             "studio lighting from the upper left, very shallow depth of field, calm and minimal." + m.NOTEXT,
})

if __name__ == "__main__":
    m.OUT.mkdir(parents=True, exist_ok=True)
    for v in sys.argv[1:]:
        m.call(v)
