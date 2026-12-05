"""The PCA card ("Which methods rank the heads alike?").

The correlation table is checked against results/per_head_scores.csv for the four scores that file ranks (final-token
attention, DLA, attribution patching, activation patching); the PCA readout (variance kept by the first two components
and the largest error of the two-dimensional arrows) is recomputed with numpy from the page's own five rank vectors.
Both tasks; also checks that clicking a dot selects its head and that nothing overflows at 390 px.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import R, D3, CHROME, BASE
import csv, re
import numpy as np
from playwright.sync_api import sync_playwright

rows = list(csv.DictReader(open(os.path.join(R, "results/per_head_scores.csv"))))
CSV = {"Final-token attention": "Attention rank", "DLA": "DLA rank", "Attr. patching": "Attr patching rank", "Act. patching": "Patching rank"}

def zcols(ranks):
    X = -np.log2(np.array(ranks, float)).T
    return (X - X.mean(0)) / X.std(0)

def pca_summary(ranks):
    Z = zcols(ranks); C = Z.T @ Z / len(Z)
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    A = V[:, :2] * np.sqrt(w[:2]); err = np.abs(C - A @ A.T)[np.triu_indices(len(C), 1)].max()
    return [round(100 * w[0] / w.sum()), round(100 * w[1] / w.sum())], round(err, 2)

errors, mismatches = [], 0
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME) if CHROME else p.chromium.launch()
    for task in ["", "?task=gt"]:
        pg = b.new_page(viewport={"width": 1280, "height": 900})
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.route("**/cdn.jsdelivr.net/npm/d3@7", lambda r: r.fulfill(body=D3, content_type="application/javascript"))
        pg.goto(BASE + task); pg.wait_for_selector("#pca svg"); pg.wait_for_timeout(400)
        keys = pg.evaluate("rankPCA().keys")
        ranks = pg.evaluate("rankPCA().keys.map(k => Array.from(stats.rank[k]))")
        stat = pg.inner_text("#pcastat")
        got = [int(x) for x in re.findall(r"(\d+)%", stat)[:2]], float(re.search(r"within (\d+\.\d+)", stat).group(1))
        want = pca_summary(ranks)
        ok = got[0] == want[0] and abs(got[1] - want[1]) < 0.006
        mismatches += not ok
        print(f"{task or 'ioi'}: readout {got} numpy {want} {'ok' if ok else 'MISMATCH'}")
        if not task:   # the CSV holds the IOI default-setting ranks
            head = pg.eval_on_selector_all("#pcatbl tr:first-child th", "t => t.map(x => x.textContent)")[1:]
            cells = pg.eval_on_selector_all("#pcatbl tr", "rs => rs.slice(1).map(r => [...r.querySelectorAll('td')].map(td => td.textContent))")
            names = [n for n in head if n in CSV]
            Zc = zcols([[int(r[CSV[n]]) for r in rows] for n in names]); Cc = Zc.T @ Zc / len(Zc)
            bad = 0
            for a, na in enumerate(names):
                for c, nc in enumerate(names):
                    if a == c: continue
                    page = float(cells[head.index(na)][head.index(nc)])
                    bad += abs(page - Cc[a, c]) > 0.006
            mismatches += bad
            print(f"   correlation cells vs per_head_scores.csv ({len(names)} scores): {'ok' if not bad else f'{bad} MISMATCHES'}")
            # click the dot of the head patching ranks first
            top = min(rows, key=lambda r: int(r["Patching rank"]))["Head"]
            pg.evaluate("""([h]) => { const [l, i] = h.split('.').map(Number), R = rankPCA(), svg = document.querySelector('#pca svg'), rect = svg.querySelector('rect[fill=transparent]');
                const c = [...svg.querySelectorAll('circle')].find(e => d3.select(e).datum() === l * 12 + i), bb = c.getBoundingClientRect();
                rect.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: bb.x + bb.width / 2, clientY: bb.y + bb.height / 2 })); }""", [top])
            pg.wait_for_timeout(300)
            sel = pg.input_value("#headin"); ok = sel == top; mismatches += not ok
            print(f"   click selects head: {sel} (want {top}) {'ok' if ok else 'MISMATCH'}")
            pg.locator("#pcacard").screenshot(path=os.path.join(os.environ.get("TEST_OUT", os.path.join(R, "tests", "out")), "pca.png"))
        pg.close()
    m = b.new_page(viewport={"width": 390, "height": 900})
    m.route("**/cdn.jsdelivr.net/npm/d3@7", lambda r: r.fulfill(body=D3, content_type="application/javascript"))
    m.goto(BASE + "?head=9.9"); m.wait_for_selector("#pca svg"); m.wait_for_timeout(400)
    print("mobile overflow:", m.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth"))
    b.close()
print("mismatches:", mismatches)
print("errors:", errors)
