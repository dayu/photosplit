"""Build a standalone comparison page from completed scores and synthetic examples.

uv run python tools/show_gap_grid.py out/grid/results.json gap-grid-results.html
"""
import base64
from collections import Counter
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from check_gap_grid import METHODS, combine, detect_photos, fixture, grid

EXAMPLES = [
    ("Shallow contact", "The gap narrows until the corners touch. Compare the number of rectangles.",
     "contact", (-1, 1.5, False, True, 3.5)),
    ("T-junction", "Follow the horizontal gap to the edge of the tall print.",
     "junction", (False,)),
    ("Printed stripe", "There is one piece of paper. Its picture contains a lid-colored stripe.",
     "single", ("straight", 17)),
    ("Pinwheel", "Four prints enclose a patch of bare lid. The center is empty.",
     "layout", ("pinwheel", 7, .5, 0)),
    ("Printed collage", "Two pictures and their shadows were printed on one framed sheet.",
     "collage", (9, 236)),
    ("Paper borders", "Check whether the crop rectangles follow the outer paper edges.",
     "bordered", ("light", 3.0)),
]


def example(title, description, group, case):
    pixels, truth, dpi, _, _ = fixture(group, case)
    boxes, wedges, lines = grid(pixels, dpi)
    existing = detect_photos(pixels, dpi).photos
    combined = combine(existing, boxes, wedges, pixels, dpi)
    h, w = pixels.shape[:2]
    thumb = cv2.resize(pixels, (640, round(640*h/w)), interpolation=cv2.INTER_AREA)
    if thumb.ndim == 3:
        thumb = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 81])
    shapes = {name: [p.corners().round(2).tolist() for p in data]
              for name, data in zip((*METHODS, "truth"), (existing, boxes, combined, truth))}
    return dict(title=title, description=description, w=w, h=h, lines=lines,
                shapes=shapes, image=base64.b64encode(jpeg).decode())


def main():
    scores, out = map(Path, sys.argv[1:])
    rows = json.loads(scores.read_text())
    groups = list(Counter(r["group"] for r in rows))
    labels = {"contact":"72-case contact benchmark", "new contact":"Fresh contact placements",
              "single":"Single prints with stripe controls", "collage":"Printed collages",
              "layout":"Packed layouts", "junction":"T-junctions", "bordered":"Bordered prints", "fresh collage":"Fresh printed collages",
              "real packed":"Packed real scans and variations", "real other":"Other real scans"}
    table = []
    for group in groups:
        cases = [r for r in rows if r["group"] == group]
        values = [sum(r[m]["passed"] for r in cases) for m in METHODS]
        table.append(f"<tr><th>{labels[group]}</th><td>{len(cases)}</td>" +
                     "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    cv2.setNumThreads(1)
    scenes = [example(*x) for x in EXAMPLES]
    out.write_text(PAGE.replace("{{rows}}", "".join(table)).replace("{{data}}", json.dumps(scenes)))


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gap-first grid comparison</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:60rem;padding:2rem 1.2rem 4rem;background:#f8f7f2;color:#202b2d;font:16px/1.45 Inter,system-ui,sans-serif}h1,h2{line-height:1.15}h1{font-size:2.5rem}h2{margin:2rem 0 .8rem}button,select{font:inherit;padding:.3rem .65rem;color:inherit}button[aria-pressed=true]{color:white;background:#255953}fieldset{margin:1rem 0;padding:.6rem;border:1px solid #b9c3bd}label{margin-right:.6rem;white-space:nowrap}svg{display:block;width:100%;height:auto;max-height:58vh;background:#e6e8e4}th,td{text-align:right;padding:.35rem .6rem;border-bottom:1px solid #c5cec7}th:first-child{text-align:left}table{border-collapse:collapse}section{overflow-x:auto}#state{font-variant-numeric:tabular-nums}
</style><h1>Gap-first grid comparison</h1><p>Does extending the visible gaps recover the physical prints on a packed scanner bed? Compare each detector on the same scan.</p>
<label>Scan <select id="case"></select></label><p id="description"></p>
<fieldset><legend>Detection method</legend><span id="methods"></span></fieldset>
<label><input type="checkbox" id="walls"> Show extended gaps</label>
<label><input type="checkbox" id="truth"> Show known paper edges</label>
<p id="state" aria-live="polite"></p><svg id="scan" role="img" aria-label="Scan with detected paper rectangles"></svg>
<h2>Passing inputs</h2><p>A simulated scan passes when every print has one crop and each visible footprint is within 1 mm. For real scans the check uses the known print count.</p>
<section><table><thead><tr><th>Inputs</th><th>Cases</th><th>Current</th><th>Grid</th><th>Combined</th></tr></thead><tbody>{{rows}}</tbody></table></section>
<p>The 84 packed real cases use two originals, each in 21 conditions with and without supplied DPI. The contact benchmark includes repeated placements at different sizes, orientations and DPI settings. The shallow-contact example informed prototype development.</p>
<script>const scenes={{data}}; const sel=document.getElementById('case'),walls=document.getElementById('walls'),truth=document.getElementById('truth'),scan=document.getElementById('scan');
scenes.forEach((s,i)=>sel.add(new Option(s.title,i)));
let method='current';const names={current:'Current',grid:'Gap-first grid',combined:'Combined'};
for(const [id,label] of Object.entries(names)){const b=document.createElement('button');b.textContent=label;b.dataset.method=id;b.onclick=()=>{method=id;draw()};document.getElementById('methods').append(b,' ')}
function outline(tag,pts,color,width,dash=''){return '<'+tag+' points="'+pts.map(p=>p.join(',')).join(' ')+'" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'" fill="none" vector-effect="non-scaling-stroke"/>'}
function draw(){const s=scenes[+sel.value];document.getElementById('description').textContent=s.description;for(const b of document.querySelectorAll('[data-method]'))b.setAttribute('aria-pressed',String(b.dataset.method===method));
scan.setAttribute('viewBox',[0,0,s.w,s.h].join(' '));let layers='<image width="'+s.w+'" height="'+s.h+'" href="data:image/jpeg;base64,'+s.image+'"/>';
if(walls.checked)for(const line of s.lines)layers+=outline('polyline',line,'#ffc340',2,'5 3');
for(const box of s.shapes[method])layers+=outline('polygon',box,'#00e0e5',2.5);
if(truth.checked)for(const box of s.shapes.truth)layers+=outline('polygon',box,'#ff5da6',1.6,'5 3');
scan.innerHTML=layers;document.getElementById('state').textContent=s.shapes[method].length+' detected (cyan) · '+s.shapes.truth.length+' physical prints'+(walls.checked?' · yellow lines show grid barriers':'')+(truth.checked?' · pink dashes show paper edges':'')}
sel.onchange=walls.onchange=truth.onchange=draw;draw()</script></html>'''

if __name__ == "__main__":
    main()
