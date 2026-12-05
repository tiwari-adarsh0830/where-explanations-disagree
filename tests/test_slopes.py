"""The rank slopegraphs (card "How does each method reorder the heads patching finds important?") and present mode.

Counts are recomputed here from results/per_head_scores.csv (default patching setting, pooled prompts) for the three
methods that file has ranks for, with the same 2x rule the page states, and compared with the page. Also checks that
clicking a line selects its head, that the selected head's end labels show its two ranks, that nothing overflows at
390 px, and that present mode hides the explanatory text and the intro and brings it back.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import R, D3, CHROME, BASE
import csv
from playwright.sync_api import sync_playwright

K = 15
rows = list(csv.DictReader(open(os.path.join(R, "results/per_head_scores.csv"))))
P = {r["Head"]: int(r["Patching rank"]) for r in rows}
COLS = {"Final-token attention to IO": "Attention rank", "Direct logit attribution": "DLA rank", "Attribution patching": "Attr patching rank"}

def expected(col):
    M = {r["Head"]: int(r[col]) for r in rows}
    under = sum(1 for h in P if P[h] <= K and M[h] >= 2 * P[h])
    over = sum(1 for h in P if M[h] <= K and P[h] >= 2 * M[h])
    return f"{under} of patching's top {K} ranked ≥2× lower · {over} of its own top {K} ranked ≥2× lower by patching", M

errors, mismatches = [], 0
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME) if CHROME else p.chromium.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 900})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.route("**/cdn.jsdelivr.net/npm/d3@7", lambda r: r.fulfill(body=D3, content_type="application/javascript"))
    pg.goto(BASE); pg.wait_for_selector("#slopes svg"); pg.wait_for_timeout(500)
    panels = pg.eval_on_selector_all("#slopes .slopebox", "bs => bs.map(b => [b.querySelector('h3').textContent, b.querySelector('.stat').textContent, b.querySelectorAll('path.hit').length])")
    print("panels:", [x[0] for x in panels])
    if len(panels) != 4: mismatches += 1; print("   expected 4 panels")
    for name, stat, nhit in panels:
        if name in COLS:
            want, M = expected(COLS[name])
            pool = sum(1 for h in P if P[h] <= K or M[h] <= K)
            ok = stat == want and nhit == pool
            mismatches += not ok
            print(f"   {name}: {'ok' if ok else 'MISMATCH'} | page: {stat} ({nhit} lines) | file: {want} ({pool} lines)")
    # click the line of patching's top head in the DLA panel; it should become the selection and show both ranks
    top = min(P, key=P.get)
    box = pg.locator("#slopes .slopebox").nth(2)
    pg.evaluate("""([i]) => { const paths = [...document.querySelectorAll('#slopes .slopebox')[2].querySelectorAll('path.hit')];
        const el = paths.find(p => d3.select(p).datum() === i); el.dispatchEvent(new MouseEvent('click', { bubbles: true })); }""",
                [int(top.split(".")[0]) * 12 + int(top.split(".")[1])])
    pg.wait_for_timeout(300)
    sel = pg.input_value("#headin")
    labels = box.locator("svg g text").all_text_contents()
    _, Mdla = expected("DLA rank")
    want_labels = {f"{top} · {P[top]}", f"{top} · {Mdla[top]}"}
    ok = sel == top and want_labels <= set(labels)
    mismatches += not ok
    print(f"click selects head: {sel} (want {top}); end labels {sorted(want_labels & set(labels))} {'ok' if ok else 'MISMATCH'}")
    # present mode
    hint_vis = lambda: pg.evaluate("getComputedStyle(document.getElementById('slopehint')).display")
    intro_vis = lambda: pg.evaluate("getComputedStyle(document.getElementById('intro-card')).display")
    before = (hint_vis(), intro_vis())
    pg.click("#presentbtn"); pg.wait_for_timeout(300)
    during = (hint_vis(), intro_vis(), pg.get_attribute("#presentbtn", "aria-pressed"))
    pg.click("#presentbtn"); pg.wait_for_timeout(300)
    after = (hint_vis(), intro_vis(), pg.get_attribute("#presentbtn", "aria-pressed"))
    ok = before[0] != "none" and during[:2] == ("none", "none") and during[2] == "true" and after[0] != "none" and after[1] != "none" and after[2] == "false"
    mismatches += not ok
    print(f"present mode: before {before}, on {during}, off {after} {'ok' if ok else 'MISMATCH'}")
    pg.locator("#slopecard").screenshot(path=os.path.join(os.environ.get("TEST_OUT", os.path.join(R, "tests", "out")), "slopes.png"))
    m = b.new_page(viewport={"width": 390, "height": 900})
    m.route("**/cdn.jsdelivr.net/npm/d3@7", lambda r: r.fulfill(body=D3, content_type="application/javascript"))
    m.goto(BASE + "?head=5.5"); m.wait_for_selector("#slopes svg"); m.wait_for_timeout(400)
    print("mobile overflow:", m.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth"))
    b.close()
print("mismatches:", mismatches)
print("errors:", errors)
