"""Ruler pictures for the readers: each picture of the marking page at 24 px a cell with the 48 x 48 grid drawn on it and row and
column numbers along all four sides.   python ruler.py <page/img> <out> ;  python ruler.py --overlay <page/img> <boxes.json> <out>
With --overlay the reader's boxes are drawn on the ruler picture (one colour per element), for a second look."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont

G, C, M = 48, 24, 30
COL = {"chimney": (255, 90, 54), "pole": (62, 198, 255), "downpipe": (176, 240, 74), "dormer": (255, 210, 62), "lamp": (232, 132, 255)}
font = ImageFont.truetype("arial.ttf", 13)


def ruler(src, boxes=None):
    im = Image.open(src).convert("RGB").resize((G * C, G * C), Image.LANCZOS); W = G * C + 2 * M; out = Image.new("RGB", (W, W), (20, 20, 22)); out.paste(im, (M, M))
    ov = Image.new("RGBA", (W, W), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for k in range(G + 1):
        a = 110 if k % 4 == 0 else 38; p = M + k * C; d.line([(p, M), (p, M + G * C)], fill=(255, 255, 255, a), width=1); d.line([(M, p), (M + G * C, p)], fill=(255, 255, 255, a), width=1)
    for e, bs in (boxes or {}).items():
        for r0, r1, c0, c1 in bs:
            d.rectangle([M + c0 * C + 1, M + r0 * C + 1, M + (c1 + 1) * C - 1, M + (r1 + 1) * C - 1], outline=COL[e] + (255,), width=3)
    out = Image.alpha_composite(out.convert("RGBA"), ov).convert("RGB"); d = ImageDraw.Draw(out)
    for k in range(G):
        s = str(k); w = d.textlength(s, font=font); p = M + k * C + C / 2; col = (255, 255, 255) if k % 4 == 0 else (150, 150, 155)
        for xy in ((p - w / 2, 8), (p - w / 2, M + G * C + 8)):
            d.text(xy, s, fill=col, font=font)
        for xy in ((M - 6 - w, p - 7), (M + G * C + 6, p - 7)):
            d.text(xy, s, fill=col, font=font)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--overlay":
        src, bx, out = sys.argv[2:5]; os.makedirs(out, exist_ok=True); B = json.load(open(bx, encoding="utf-8"))
        for n, r in B.items():
            ruler(os.path.join(src, n + ".jpg"), {e: r.get(e, []) for e in COL}).save(os.path.join(out, n + ".jpg"), quality=88)
        print(len(B), "overlays written")
    else:
        src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); names = sorted(f[:-4] for f in os.listdir(src) if f.endswith(".jpg"))
        for n in names:
            ruler(os.path.join(src, n + ".jpg")).save(os.path.join(out, n + ".jpg"), quality=88)
        print(len(names), "ruler pictures written,", ruler(os.path.join(src, names[0] + ".jpg")).size)
