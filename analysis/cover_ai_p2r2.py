"""Part 2 cover, round 2 (owner 2026-12-07: "2편 표지사진 뭔가 더 개선해보고 싶은데 디자인 3편 했던
것처럼 진행해줄 수 있어?"). Three new physical metaphors, run the way Part 3's round 3 was.

Plates only: the scene with nothing in it that carries the message. What carries it (the ripples
and which of them are big, the ropes and which of them are taut) is drawn in code by
analysis/cover_p2r2.py. Same call and pricing as analysis/cover_ai_p2.py; this round has its own
ledger and budget (USD 0.50).

    python analysis/cover_ai_p2r2.py VARIANT [VARIANT ...]     # variants: pond, ropes, paper, pond2, ropes2
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cover_ai_p2 as m  # noqa: E402

m.LEDGER = m.OUT / "ledger-p2-r2.jsonl"
m.BUDGET = 0.50
m.PROMPTS.update({
    "pond": "Fine-art landscape photograph of a perfectly still forest pond at dusk, seen from a low angle "
            "just above the water, 16:9. The water fills almost the whole frame and is glassy and flat like "
            "a black mirror, with no ripples at all. It reflects dark green tree silhouettes and a warm amber "
            "and gold evening sky, so the reflection lays soft broad bands of gold, deep green and near black "
            "across the water. A thin dark line of far shore and trees along the very top edge. No rain, no "
            "objects, no birds, no reeds, no lily pads, no boats, nothing floating. Low key, calm, minimal, "
            "deep bottle green and black with warm gold light." + m.NOTEXT,
    "ropes": "Minimal architectural studio photograph in a bright whitewashed loft with soft even daylight "
             "from a high window on the left, 16:9, straight-on front view. A massive rough-hewn horizontal "
             "oak beam is fixed across the top of the frame, wall to wall. In the lower third a long heavy pale "
             "limestone slab hangs perfectly level, the same length as the beam, with a wide band of empty "
             "space between beam and slab. Nothing connects beam and slab: no ropes, no chains, no cables, no "
             "rods, no hooks. A plain pale warm plaster wall behind, a soft shadow of the slab on the wall, "
             "airy, calm, minimal, warm off-white, oak and stone tones." + m.NOTEXT,
})
m.PROMPTS["paper"] = ("Overhead flat-lay fine-art photograph of one large sheet of handmade white washi paper "
                      "with soft visible fibres and deckled edges, lying flat on a pale bleached ash wood table, 16:9. "
                      "The paper fills most of the frame, a narrow margin of wood shows around it. The paper is "
                      "completely blank and clean: no ink, no marks, no drawing, no objects on it or near it. Soft "
                      "diffuse daylight from the upper left, a faint shadow under the paper edge, airy, calm and "
                      "minimal, warm white and pale wood tones." + m.NOTEXT)
m.PROMPTS["pond2"] = m.PROMPTS["pond"].replace("forest pond at dusk", "dark lake at dusk").replace(
    "dark green tree silhouettes", "a dark wooded hillside")
m.PROMPTS["ropes2"] = m.PROMPTS["ropes"].replace("limestone slab", "slab of dark weathered granite")

if __name__ == "__main__":
    m.OUT.mkdir(parents=True, exist_ok=True)
    for v in sys.argv[1:]:
        m.call(v)
