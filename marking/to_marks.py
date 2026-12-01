"""A reader's rectangles (rows and columns of cells, inclusive) -> a marks file in the page's form.
    python to_marks.py <who> <out.json> <boxes.json> [<boxes.json> ...]"""
import json, sys

G = 48; EL = ["chimney", "pole", "downpipe", "dormer", "lamp"]
who, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]; marks = {}; bad = []
for f in files:
    for n, r in json.load(open(f, encoding="utf-8")).items():
        assert n not in marks, f"{n} twice"; cells = {}
        for e in EL:
            s = set()
            for b in r.get(e, []):
                if len(b) != 4 or not all(isinstance(v, int) for v in b) or not (0 <= b[0] <= b[1] < G and 0 <= b[2] <= b[3] < G):
                    bad.append((n, e, b)); continue
                s |= {y * G + x for y in range(b[0], b[1] + 1) for x in range(b[2], b[3] + 1)}
            if s:
                cells[e] = sorted(s)
        marks[n] = dict(cells=cells, done=True, unsure=bool(r.get("unsure")), off=False, off_reader=bool(r.get("off")), note=str(r.get("note", "")))     # a reader's "off" is kept as a flag; the picture stays in the counts
json.dump(dict(what="elements marked by a reader (an agent that saw the plain pictures with a grid, no activation), as rectangles of cells", version=1, who=who, grid=G, elements=EL, marks=marks),
          open(out, "w", encoding="utf-8"), indent=1)
print(f"{who}: {len(marks)} pictures; rectangles left out as malformed: {len(bad)} {bad[:5]}; flagged off by the reader {sum(m['off_reader'] for m in marks.values())}; unsure {sum(m['unsure'] for m in marks.values())}")
