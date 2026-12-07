"""Part 3 cover, photoreal round (owner request 2026-12-07: photoreal versions next to the code-drawn
candidates, everything compared together).

One generateContent call per plate with the local GEMINI_API_KEY (read from the environment, never
printed). The plate is only the scene (a TPU-like package, a die surface, two packages); what carries
the meaning (small packed tiles, the expansion at the array, the clogged vs thin lane) is drawn in
code by analysis/cover_ai_p3_composite.py. Prices as in Part 1's analysis/cover_ai.py (Gemini API
pricing page, read 2026-12-05). Budget USD 0.60 for this round; each call's tokens and cost go to
docs/figures/cover/ai/ledger-p3.jsonl and docs/journal.md.

    python analysis/cover_ai_p3.py VARIANT [VARIANT ...]     # variants: chip, grid, pair
"""
import base64, json, os, pathlib, sys, time, urllib.request

MODEL = "gemini-nano-banana-2.1"
P_IN, P_TXT, P_IMG = 1.50e-6, 7.50e-6, 30e-6
WORST, BUDGET = 0.12, 0.60
OUT = pathlib.Path("docs/figures/cover/ai")
LEDGER = OUT / "ledger-p3.jsonl"

NOTEXT = " No text, no numbers, no letters, no labels, no logos, no brand names, no markings anywhere in the image."
PROMPTS = {
    "chip": "Macro studio product photograph of one bare AI accelerator chip package mounted on a dark navy "
            "circuit board, seen from the front-left at about 35 degrees above, 16:9. The package fills the "
            "right two thirds of the frame: a large square dark silicon die set in a brushed steel frame. On the "
            "left side of the package, outside the die, four small rectangular memory stacks stand in a row from "
            "front to back, each visibly built from many thin stacked silicon layers. A wide smooth empty "
            "copper channel runs straight from the front memory stack across the package to the left edge of "
            "the die. The die surface carries a fine perfectly regular square grid. Cool blue and teal studio "
            "lighting with a soft rim light, deep navy background, shallow depth of field, clean and minimal." + NOTEXT,
    "grid": "Extreme macro photograph of a silicon chip surface at a low oblique angle, 16:9. A large perfectly "
            "regular square grid of identical small raised compute cells, 16 by 16, fills the right two thirds of "
            "the frame and recedes toward the top right like a tiny city of tiles. Along its left edge runs a "
            "smooth, empty, slightly recessed metal channel. All cells are dark and unlit. Cool blue and violet "
            "iridescent sheen, soft studio light from the top left, dark background, shallow depth of field." + NOTEXT,
    "pair": "Studio product photograph of a dark navy circuit board seen from above at a slight angle, 16:9, "
            "symmetric composition. Two identical bare chip packages sit side by side, one in the left half "
            "and one in the right half, same size and same height. Each package is a square dark silicon die in "
            "a brushed steel frame, with one small rectangular memory stack of thin stacked layers to its left, "
            "joined to the die by a smooth empty copper channel. The die surfaces carry a fine regular square "
            "grid. Even cool blue studio lighting, soft shadows, clean and minimal." + NOTEXT,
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
    path = OUT / f"p3-plate-{variant}-{n}.png" if img else None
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
