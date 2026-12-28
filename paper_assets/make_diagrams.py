"""Turns the draw.io files in diagrams/ into the PDF diagrams of the report.
Needs Google Chrome. Run with: python3 make_diagrams.py"""
import glob, os, shutil, subprocess, sys, tempfile
import xml.etree.ElementTree as ET

CHROME = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") \
    or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAD = 2


def style_of(cell):
    return dict((p.split("=", 1) + ["1"])[:2] for p in cell.get("style").split(";") if p)


def box(cell, s):
    g = cell.find("mxGeometry")
    x, y, w, h = (float(g.get(k)) for k in ("x", "y", "width", "height"))
    if s.get("shape") == "singleArrow":
        shaft, head = float(s["arrowWidth"]) * h / 2, w * (1 - float(s["arrowSize"]))
        pts = [(0, h/2 - shaft), (head, h/2 - shaft), (head, 0), (w, h/2), (head, h), (head, h/2 + shaft), (0, h/2 + shaft)]
        d = " ".join(f"{x + a},{y + b}" for a, b in pts)
        return f'<svg><polygon points="{d}" fill="{s["fillColor"]}"/></svg>'
    css = f"left:{x}px;top:{y}px;width:{w}px;height:{h}px;"
    if s.get("fillColor", "none") != "none":
        css += f"background:{s['fillColor']};"
    if s.get("strokeColor", "none") != "none":
        css += f"border:{s['strokeWidth']}px {'dashed' if s.get('dashed') == '1' else 'solid'} {s['strokeColor']};"
    if s.get("rounded") == "1":
        css += f"border-radius:{float(s['arcSize']) / 2}px;"
    align = s.get("align", "center")
    css += f"font-size:{s['fontSize']}px;color:{s['fontColor']};text-align:{align};padding:0 {s.get('spacing', 0)}px;"
    css += "justify-content:" + {"left": "flex-start", "right": "flex-end"}.get(align, "center") + ";"
    return f'<div style="{css}"><span>{cell.get("value") or ""}</span></div>'


def edge(cell, s, n):
    g = cell.find("mxGeometry")
    p = {q.get("as"): (float(q.get("x")), float(q.get("y"))) for q in g.findall("mxPoint")}
    pts = [p["sourcePoint"]] + [(float(q.get("x")), float(q.get("y"))) for q in g.findall("Array/mxPoint")] + [p["targetPoint"]]
    d = f"M{pts[0][0]},{pts[0][1]}"
    for a, b, c in zip(pts, pts[1:], pts[2:]):      # round the corners
        near = []
        for q in (a, c):
            length = max(abs(q[0] - b[0]) + abs(q[1] - b[1]), 1e-6)
            r = min(6, length / 2) / length
            near.append((b[0] + (q[0] - b[0]) * r, b[1] + (q[1] - b[1]) * r))
        d += f" L{near[0][0]},{near[0][1]} Q{b[0]},{b[1]} {near[1][0]},{near[1][1]}"
    d += f" L{pts[-1][0]},{pts[-1][1]}"
    colour, end, marker = s["strokeColor"], "", ""
    if s.get("endArrow", "none") != "none":
        marker = (f'<marker id="m{n}" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto">'
                  f'<path d="M0,0.8 L8,4 L0,7.2 z" fill="{colour}"/></marker>')
        end = f' marker-end="url(#m{n})"'
    dash = ' stroke-dasharray="3 2"' if s.get("dashed") == "1" else ""
    return f'<svg>{marker}<path d="{d}" fill="none" stroke="{colour}" stroke-width="{s["strokeWidth"]}"{dash}{end}/></svg>'


def build(path, out):
    model = ET.parse(path).find(".//mxGraphModel")
    w, h = (float(model.get(k)) for k in ("pageWidth", "pageHeight"))
    body = ""
    for n, cell in enumerate(model.iter("mxCell")):
        if cell.get("style"):
            s = style_of(cell)
            body += edge(cell, s, n) if cell.get("edge") else box(cell, s)
    page = f"""<!DOCTYPE html><meta charset="utf-8"><style>
@page {{ size: {w + 2 * PAD}px {h + 2 * PAD}px; margin: 0 }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact }} body {{ margin: 0 }}
main {{ position: absolute; left: {PAD}px; top: {PAD}px; width: {w}px; height: {h}px; font-family: Arial, Helvetica, sans-serif }}
main > * {{ position: absolute }} main > svg {{ left: 0; top: 0; width: {w}px; height: {h}px; overflow: visible }}
main > div {{ display: flex; align-items: center; line-height: 1.2 }}
</style><main>{body}</main>"""
    with tempfile.TemporaryDirectory() as tmp:
        html = os.path.join(tmp, "p.html")
        with open(html, "w") as f:
            f.write(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.abspath(out)}", "file://" + html], check=True, capture_output=True, timeout=120)


if __name__ == "__main__":
    for path in sorted(glob.glob("diagrams/*.drawio")):
        out = f"figures/{os.path.basename(path)[:-7]}.pdf"
        build(path, out)
        print("wrote", out)
