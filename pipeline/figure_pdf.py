"""Turn SVG figures saved with the page's "Save SVG" button into PDFs (and optionally PNGs) for the paper.

Renders each SVG in headless Chromium (Playwright, the same dependency the page tests use), so the font embedded in
the SVG and the text widths it was laid out with are kept. cairosvg ignores both (it uses system fonts and drops
textLength and paint-order), which shifts bold numbers and hides haloed labels, so it is not used here.

Usage, from the repo root:  python3 pipeline/figure_pdf.py figure1.svg [figure2.svg ...] [--png]
Writes figure1.pdf (and figure1.png at 2x with --png) next to each SVG.
"""
import os, sys, re
from playwright.sync_api import sync_playwright

files = [f for f in sys.argv[1:] if f.endswith(".svg")]
png = "--png" in sys.argv
if not files:
    sys.exit(__doc__)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
    for f in files:
        head = open(f, encoding="utf-8").read(4000)
        w = float(re.search(r'<svg[^>]*\swidth="([\d.]+)"', head).group(1)); h = float(re.search(r'<svg[^>]*\sheight="([\d.]+)"', head).group(1))
        pg = b.new_page(viewport={"width": int(w + 1), "height": int(h + 1)}, device_scale_factor=2)
        pg.goto("file://" + os.path.abspath(f)); pg.wait_for_timeout(300)
        pg.evaluate("document.fonts.ready")
        out = os.path.splitext(f)[0]
        pg.pdf(path=out + ".pdf", width=f"{w}px", height=f"{h}px", print_background=True, page_ranges="1")
        if png:
            pg.screenshot(path=out + ".png", clip={"x": 0, "y": 0, "width": w, "height": h})
        print(f"{f} -> {out}.pdf" + (f", {out}.png" if png else "") + f"  ({w:.0f} x {h:.0f} px)")
        pg.close()
    b.close()
