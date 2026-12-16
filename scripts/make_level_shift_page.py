#!/usr/bin/env python3
"""Task 6 level-shift review page (local, never uploaded).

    python scripts/make_level_shift_page.py [--review-dir outputs/task6/level_shift_review]

Cuts each study's two panels (midline sag T2 and T1) out of the existing sheets made by
review_level_shifts.py and writes review/level_shift.html with review/img/. Nothing is
recomputed and no DICOM is read: the panels are the sheet pixels. One study per screen;
the PI picks a verdict (transitional / nnunet_error / rsna_error / indeterminate) and an
optional note; answers are kept in the browser (localStorage) and "Save CSV" downloads
level_shift_review.csv with the verdict and note columns filled.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

VERDICTS = [("transitional", "Transitional vertebra"),
            ("nnunet_error", "nnU-Net error"),
            ("rsna_error", "RSNA labelling error"),
            ("indeterminate", "Indeterminate (can't tell which count is right)")]
NCOLS = 4


def cells(a: np.ndarray, n_panels: int, ncols: int = NCOLS):
    """Grid cells (top, bottom, left, right) of a levels_sheet, in panel order.

    Bands of non-white rows: the first is the suptitle, the last the legend; the panel
    grid lies between them. Row cuts are moved to the first all-white row near the
    nominal cut in each column, so a cell holds its title and panel."""
    nwm = a < 235
    runs, _ = ndimage.label(nwm.mean(1) > 0.002)
    bands = [(o[0].start, o[0].stop) for o in ndimage.find_objects(runs)]
    if len(bands) < 3:
        raise ValueError("sheet layout not recognised")
    y0, y1 = bands[1][0], bands[-2][1]
    nr = int(np.ceil(n_panels / ncols))
    h, w = (y1 - y0) / nr, a.shape[1] / ncols
    out = []
    for r in range(nr):
        for c in range(ncols):
            x0, x1 = int(c * w), int((c + 1) * w)
            frac = nwm[:, x0:x1].mean(1)

            def cut(y):
                ws = [i for i in range(int(y - 90), min(int(y + 90), len(frac))) if frac[i] == 0]
                return ws[0] if ws else int(y)
            top = max(y0 - 4, 0) if r == 0 else cut(y0 + r * h)
            bot = min(y1 + 4, a.shape[0]) if r == nr - 1 else cut(y0 + (r + 1) * h)
            out.append((top, bot, x0, x1))
    return out[:n_panels]


def cut_panels(review: pd.DataFrame, sheets_dir: Path, img_dir: Path) -> dict:
    """Panel files per study: {study_id: {"T2": name, "T1": name}}, in sheet order
    (each study gives its T2 then its T1 panel; a study with an error gives fewer)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for sheet, g in review.groupby("sheet", sort=False):
        order = []
        for _, r in g.iterrows():
            for seq, col in (("T2", "t2_series"), ("T1", "t1_series")):
                if pd.notna(r[col]) and str(r[col]).strip():
                    order.append((r.study_id, seq))
        im = Image.open(sheets_dir / sheet).convert("RGB")
        boxes = cells(np.asarray(im.convert("L")), len(order))
        for (sid, seq), (t, b, l, rr) in zip(order, boxes):
            name = f"{sid}_{seq}.png"
            im.crop((l, t, rr, b)).save(img_dir / name)
            files.setdefault(int(sid), {})[seq] = name
    return files


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>PAHS-LumbarAI level-shift review</title>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#111;color:#ddd}
 header{position:sticky;top:0;background:#1b1b1b;padding:8px 14px;display:flex;gap:12px;align-items:center;
   border-bottom:1px solid #333;z-index:2;flex-wrap:wrap}
 header b{color:#fff} button{background:#2d2d2d;color:#eee;border:1px solid #555;border-radius:4px;
   padding:4px 10px;cursor:pointer} button:hover{background:#3a3a3a}
 #bar{width:200px;height:8px;background:#333;border-radius:4px;overflow:hidden} #bar div{height:100%;background:#4caf50}
 main{display:flex;gap:16px;padding:12px 14px;align-items:flex-start}
 .pan{text-align:center} .pan img{width:min(36vw,640px);background:#fff;border:1px solid #333;cursor:zoom-in}
 .pan div{font-size:13px;color:#aaa;margin:2px 0 4px}
 #side{width:340px;flex:none;font-size:13px;line-height:1.45}
 #side table td{padding:1px 6px 1px 0;vertical-align:top} #side table td:first-child{color:#888;white-space:nowrap}
 .v{display:block;margin:5px 0;padding:7px 10px;border:1px solid #444;border-radius:5px;cursor:pointer;background:#1d1d1d}
 .v.sel{border-color:#4caf50;background:#1f3320;color:#fff} kbd{background:#333;border-radius:3px;padding:0 4px;color:#eee}
 textarea{width:100%;height:70px;background:#1d1d1d;color:#ddd;border:1px solid #444;box-sizing:border-box}
 .hint{color:#c9a94a;margin:8px 0} .done{color:#4caf50}
 #zoom{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:5;cursor:zoom-out;overflow:auto;text-align:center}
 #zoom img{height:96vh;margin-top:2vh;background:#fff}
 select{background:#222;color:#ddd;border:1px solid #444}
</style></head><body>
<header>
 <b>Level-shift review</b><span id="pos"></span><div id="bar"><div></div></div><span id="count"></span>
 <button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button>
 <button id="first">First unreviewed</button>
 <select id="jump"></select>
 <button id="save">Save CSV</button>
 <label style="font-size:12px">Load CSV <input type="file" id="load" accept=".csv"></label>
</header>
<main>
 <div class="pan"><div id="capT2"></div><img id="imT2"></div>
 <div class="pan"><div id="capT1"></div><img id="imT1"></div>
 <div id="side">
  <div style="font-size:16px;color:#fff;margin-bottom:4px" id="title"></div>
  <table id="info"></table>
  <div class="hint" id="hint"></div>
  <div id="verdicts"></div>
  <textarea id="note" placeholder="Note (optional)"></textarea>
  <div style="color:#888;margin-top:8px;font-size:12px">Keys: <kbd>1</kbd>&ndash;<kbd>4</kbd> verdict,
   <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> previous/next, click an image to enlarge. Answers stay in this browser
   until you clear its site data; <b>Save CSV</b> downloads <code>level_shift_review.csv</code> &mdash;
   put it in <code>outputs/task6/level_shift_review/</code>.</div>
 </div>
</main>
<div id="zoom"><img></div>
<script>
const CASES = __CASES__;
const COLS = __COLS__;
const VERDICTS = __VERDICTS__;
const KEY = "pahs_level_shift_review_v1";
const HINTS = {
 "one side only": "One side shifted, the other sequence agrees with RSNA: usually an RSNA labelling error.",
 "T2-placed conditions only": "Only the T2-placed conditions shifted (T1 agrees): usually nnU-Net error on T2. Check which sequence is wrong.",
 "T1-placed (foramina) only": "Only the T1 foramina shifted (T2 agrees): usually nnU-Net error on T1. Check which sequence is wrong.",
 "T1 and T2": "Both sequences shifted the same way: a counting question (transitional L5/S1, or one count wrong)."};
let st = JSON.parse(localStorage.getItem(KEY) || "{}");
for (const c of CASES) if (!st[c.study_id] && (c.verdict || c.note)) st[c.study_id] = {verdict: c.verdict || "", note: c.note || ""};
let i = 0;
const $ = id => document.getElementById(id);
function persist(){ localStorage.setItem(KEY, JSON.stringify(st)); }
function nDone(){ return CASES.filter(c => (st[c.study_id]||{}).verdict).length; }
function esc(s){ return String(s ?? "").replace(/[&<>"]/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[m])); }
function render(){
  const c = CASES[i], s = st[c.study_id] || {verdict:"", note:""};
  $("pos").textContent = `${i+1} / ${CASES.length}`;
  const d = nDone(); $("count").innerHTML = d === CASES.length ? `<span class="done">all ${d} done</span>` : `${d} done`;
  $("bar").firstElementChild.style.width = (100*d/CASES.length) + "%";
  $("title").textContent = `${c.study_id} (${c.partition})`;
  for (const q of ["T2","T1"]) {
    const f = c.img[q]; $("im"+q).src = f ? "img/" + f : ""; $("im"+q).style.display = f ? "" : "none";
    $("cap"+q).textContent = q === "T2" ? `Sag T2 / ${c.t2_series}: canal points` : `Sag T1 / ${c.t1_series}: foramen points`;
  }
  const rows = [["Pattern", c.pattern], ["Shifted by condition", c.shifted_by_condition],
    ["Levels shifted", c.n_levels_shifted], ["Points shifted", `${c.n_coords_shifted} / ${c.n_coords}`],
    ["Direction", c.usual_step == 1 ? "nnU-Net one level lower than RSNA (+1)" : c.usual_step == -1 ? "nnU-Net one level higher than RSNA (-1)" : c.usual_step],
    ["T2 centroids", c.shifted_t2_centroid], ["T1 centroids", c.shifted_t1_centroid], ["Mapping", c.mapping]];
  $("info").innerHTML = rows.map(r => `<tr><td>${r[0]}</td><td>${esc(r[1])}</td></tr>`).join("");
  $("hint").textContent = HINTS[c.pattern] || "";
  $("verdicts").innerHTML = VERDICTS.map((v,k) => `<label class="v ${s.verdict===v[0]?"sel":""}" data-v="${v[0]}"><kbd>${k+1}</kbd> ${v[1]}</label>`).join("");
  document.querySelectorAll(".v").forEach(el => el.onclick = () => setV(el.dataset.v));
  $("note").value = s.note || "";
  $("jump").value = i;
}
function setV(v){ const c = CASES[i]; st[c.study_id] = Object.assign(st[c.study_id] || {note:""}, {verdict: v}); persist(); render(); }
function go(k){ i = Math.max(0, Math.min(CASES.length-1, k)); render(); window.scrollTo(0,0); }
$("note").oninput = e => { const c = CASES[i]; st[c.study_id] = Object.assign(st[c.study_id] || {verdict:""}, {note: e.target.value}); persist(); };
$("prev").onclick = () => go(i-1); $("next").onclick = () => go(i+1);
$("first").onclick = () => { const k = CASES.findIndex(c => !(st[c.study_id]||{}).verdict); go(k < 0 ? 0 : k); };
$("jump").innerHTML = CASES.map((c,k) => `<option value="${k}">${k+1}. ${c.study_id} (${c.partition}, ${esc(c.pattern)})</option>`).join("");
$("jump").onchange = e => go(+e.target.value);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight") go(i+1); else if (e.key === "ArrowLeft") go(i-1);
  else if (e.key === "Escape") $("zoom").style.display = "none";
  else if (/^[1-4]$/.test(e.key)) setV(VERDICTS[+e.key-1][0]);
});
for (const q of ["T2","T1"]) $("im"+q).onclick = e => { $("zoom").querySelector("img").src = e.target.src; $("zoom").style.display = "block"; };
$("zoom").onclick = () => $("zoom").style.display = "none";
function csvCell(v){ v = String(v ?? ""); return /[",\n]/.test(v) ? '"' + v.replace(/"/g,'""') + '"' : v; }
$("save").onclick = () => {
  const lines = [COLS.join(",")];
  for (const c of CASES) { const s = st[c.study_id] || {};
    lines.push(COLS.map(k => csvCell(k === "verdict" ? s.verdict : k === "note" ? s.note : c[k])).join(",")); }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  a.download = "level_shift_review.csv"; a.click();
};
function parseCSV(t){ const rows=[]; let r=[], f="", q=false;
  for (let k=0;k<t.length;k++){ const ch=t[k];
    if (q){ if (ch=='"'){ if (t[k+1]=='"'){f+='"';k++;} else q=false; } else f+=ch; }
    else if (ch=='"') q=true; else if (ch==','){r.push(f);f="";} else if (ch=='\n'){r.push(f);rows.push(r);r=[];f="";}
    else if (ch!='\r') f+=ch; }
  if (f||r.length){r.push(f);rows.push(r);} return rows; }
$("load").onchange = e => { const fr = new FileReader(); fr.onload = () => {
  const rows = parseCSV(fr.result), h = rows[0], si = h.indexOf("study_id"), vi = h.indexOf("verdict"), ni = h.indexOf("note");
  let n = 0; for (const r of rows.slice(1)) if (r[si] && (r[vi] || r[ni])) { st[r[si]] = {verdict: r[vi] || "", note: r[ni] || ""}; n++; }
  persist(); render(); alert(`Loaded ${n} answers`); }; fr.readAsText(e.target.files[0]); };
render();
</script></body></html>
"""


def write_page(review: pd.DataFrame, files: dict, path: Path):
    cases = []
    for _, r in review.iterrows():
        d = {k: ("" if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
        d["study_id"] = str(int(r.study_id))
        for k in ("t2_series", "t1_series"):
            d[k] = "" if pd.isna(r[k]) else str(int(float(r[k])))
        d["img"] = files.get(int(r.study_id), {})
        cases.append(d)
    html = (PAGE.replace("__CASES__", json.dumps(cases))
                .replace("__COLS__", json.dumps(list(review.columns)))
                .replace("__VERDICTS__", json.dumps(VERDICTS)))
    path.write_text(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-dir", default="outputs/task6/level_shift_review")
    args = ap.parse_args()
    rd = Path(args.review_dir)
    review = pd.read_csv(rd / "level_shift_review.csv")
    # validation first, then train, each in sheet order
    review = review.sort_values("partition", key=lambda s: s.map({"val": 0, "train": 1}), kind="stable")
    out = rd / "review"
    files = cut_panels(review, rd / "sheets", out / "img")
    n_img = sum(len(v) for v in files.values())
    expected = int(review.t2_series.notna().sum() + review.t1_series.notna().sum())
    write_page(review, files, out / "level_shift.html")
    print(f"{len(review)} studies, {n_img} / {expected} panels cut")
    print(f"Open {out / 'level_shift.html'} in a browser (keep img/ next to it).")
    if n_img != expected:
        raise SystemExit("panel count mismatch")


if __name__ == "__main__":
    main()
