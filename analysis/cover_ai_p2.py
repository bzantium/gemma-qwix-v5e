"""Part 2 cover, photoreal round (owner request 2026-12-06, after the flat candidates were rejected).

One generateContent call per plate with the local GEMINI_API_KEY (read from the environment, never
printed). The plate is only the scene; what carries the meaning (which channels are loud, how many
cells, how even the fill is) is drawn in code by analysis/cover_ai_p2_composite.py. Prices as in
analysis/cover_ai.py (Gemini API pricing page, read 2026-12-05). Budget USD 0.60 for this round;
each call's tokens and cost go to docs/figures/cover/ai/ledger-p2.jsonl and docs/journal.md.

    python analysis/cover_ai_p2.py VARIANT [VARIANT ...]     # variants: console, ice, sand
"""
import base64, json, os, pathlib, sys, time, urllib.request

MODEL = "gemini-nano-banana-2.1"
P_IN, P_TXT, P_IMG = 1.50e-6, 7.50e-6, 30e-6
WORST, BUDGET = 0.12, 0.60
OUT = pathlib.Path("docs/figures/cover/ai")
LEDGER = OUT / "ledger-p2.jsonl"

NOTEXT = " No text, no numbers, no letters, no labels, no logos, no brand names anywhere in the image."
PROMPTS = {
    "console": "Photograph of a professional analog recording studio mixing console, seen from straight in "
               "front and slightly above, filling the frame, 16:9. A row of sixteen identical channel strips "
               "side by side. Above the strips runs a meter bridge: sixteen identical tall narrow vertical LED "
               "meter columns, one per strip, evenly spaced, perfectly vertical, every LED segment dark and "
               "unlit (black glass). Below, each strip has a column of black knobs and a long fader slot near "
               "the bottom; all sixteen fader caps sit at exactly the same low position. Dark studio, warm "
               "low practical lighting from above, shallow depth of field at the far edges, rich blacks." + NOTEXT,
    "ice": "Overhead flat-lay photograph, camera pointing straight down, 16:9. On a pale grey-blue concrete "
           "countertop, a single empty white plastic ice cube tray lies in the center-right, "
           "perfectly aligned with the frame edges: a regular grid of square cells, 4 rows by 8 columns, all "
           "cells completely empty and dry. To the left of the tray stand two clear drinking glasses seen "
           "from above, filled to the brim with water. Soft diffuse daylight from the top left, gentle "
           "shadows, clean minimal styling, muted cool colors." + NOTEXT,
    "sand": "Photograph of a Japanese zen dry garden, seen from a low three-quarter angle, 16:9. Fine pale "
            "grey-white gravel sand fills a rectangular bed bordered by a dark wooden frame. On the left side "
            "stand exactly two tall smooth conical piles of the same sand, side by side. The rest of the bed, "
            "center and right, is raked perfectly level with large concentric circular rake lines around a "
            "single flat dark stone. Soft overcast morning light, gentle shadows in the rake grooves, moss at "
            "the far edge, quiet muted colors, shallow depth of field." + NOTEXT,
}


def spent():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in LEDGER.read_text().splitlines() if l.strip())


def cost(u):
    img = sum(x.get("tokenCount", 0) for x in u.get("candidatesTokensDetails", []) if x.get("modality") == "IMAGE")
    txt = max(0, u.get("candidatesTokenCount", 0) - img) + u.get("thoughtsTokenCount", 0)
    return round(u.get("promptTokenCount", 0) * P_IN + img * P_IMG + txt * P_TXT, 5), \
        {"prompt": u.get("promptTokenCount", 0), "image": img, "text_thinking": txt}


def call(variant):
    if spent() + WORST > BUDGET:
        sys.exit(f"budget: spent {spent():.3f}, one more call could pass {BUDGET}")
    body = {"contents": [{"parts": [{"text": PROMPTS[variant]}]}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"}}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"})
    t0 = time.time(); err = None; img = None; u = {}
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=240).read())
        u = d.get("usageMetadata", {})
        for p in (d.get("candidates") or [{}])[0].get("content", {}).get("parts", []):
            if "inlineData" in p:
                img = base64.b64decode(p["inlineData"]["data"])
    except Exception as e:
        err = type(e).__name__ + (f" {e.code}" if hasattr(e, "code") else "")
    usd, tok = cost(u) if u else (WORST, {})
    n = len(LEDGER.read_text().splitlines()) + 1 if LEDGER.exists() else 1
    path = OUT / f"p2-plate-{variant}-{n}.png" if img else None
    if img:
        path.write_bytes(img)
    rec = {"n": n, "variant": variant, "model": MODEL, "size": "2K 16:9", "usd": usd, "tokens": tok,
           "seconds": round(time.time() - t0, 1), "file": str(path) if path else None, "error": err,
           "date": time.strftime("%Y-%m-%d %H:%M")}
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), f"total {spent():.4f}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for v in sys.argv[1:]:
        call(v)
