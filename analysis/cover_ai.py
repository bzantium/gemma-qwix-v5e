"""Cover round 5: AI-generated still-life plates for cover C (two kitchen scales), owner request
2026-12-06. One generateContent call per variant with the local GEMINI_API_KEY (read from the
environment, never printed). Prices as read from the Gemini API pricing page on 2026-12-05: input USD 1.50 per
1M tokens, text/thinking output USD 7.50 per 1M, image output USD 30 per 1M. Budget USD 0.50 total;
each call's tokens and cost go to docs/figures/cover/ai/ledger.jsonl and docs/journal.md.

    python analysis/cover_ai.py VARIANT [VARIANT ...]     # variants: kraft, bench, linen
"""
import base64, json, os, pathlib, sys, time, urllib.request

MODEL = "gemini-nano-banana-2.1"
P_IN, P_TXT, P_IMG = 1.50e-6, 7.50e-6, 30e-6
WORST, BUDGET = 0.12, 0.50
OUT = pathlib.Path("docs/figures/cover/ai")
LEDGER = OUT / "ledger.jsonl"

COMMON = ("Editorial still-life photograph, straight-on front view at table height, 16:9. Two identical "
          "vintage enamel kitchen scales stand side by side with space between them, the same model, same "
          "cream color, same size, both facing the camera squarely. Each scale has a large round dial on its "
          "front with a chrome bezel; the dial faces are completely blank smooth cream: no markings, no tick "
          "marks, no numbers, no needle, no text. On each scale's flat brass pan sits the same small square "
          "ceramic tile, its top face showing a regular grid of small light and dark grey squares, 8 columns "
          "by 4 rows. No text, no numbers, no letters, no logos anywhere in the image. ")
SURF = {
    "kraft": "They stand on a sheet of brown kraft paper on a table; soft window light from the left, gentle "
             "shadows, shallow depth of field, warm muted colors, darker vignette at the edges.",
    "bench": "They stand on a warm oiled walnut workbench; low late-afternoon window light from the left, "
             "soft long shadows, shallow depth of field, a dark workshop background falling off into blur.",
    "linen": "They stand on a deep terracotta linen tablecloth; soft diffuse daylight from above left, gentle "
             "shadows, shallow depth of field, a plain dark olive wall behind, rich but muted colors.",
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
    prompt = COMMON + SURF[variant]
    body = {"contents": [{"parts": [{"text": prompt}]}],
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
    path = OUT / f"plate-{variant}-{n}.png" if img else None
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
