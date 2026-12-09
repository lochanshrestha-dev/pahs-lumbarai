"""Task 8: a self-contained local HTML page for the PI's manual QC of the Task 7
bundles. One screen per study x pathway, in a fixed random order, with the pathway
not shown (blinded). Each stack of each level gets OK or a failure type; the log is
kept in the browser (localStorage) and saved as CSV with the "Save log" button.

The page and its images stay on the reviewer's computer; nothing is uploaded.
"""
from __future__ import annotations

import json
from pathlib import Path

FAILURE_TYPES = [
    "wrong level",
    "target not in crop",
    "wrong slice",          # sagittal not midline / not through the foramen; axial not through the disc
    "wrong side",
    "image quality",
    "other",
]

STACK_NAMES = {"sag_t2_mid": "Midline sag T2", "sag_t1_left": "Left parasag T1",
               "sag_t1_right": "Right parasag T1", "ax_t2": "Axial T2"}

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>PAHS-LumbarAI Task 8 QC</title>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#111;color:#ddd}
 header{position:sticky;top:0;background:#1b1b1b;padding:8px 14px;display:flex;gap:14px;align-items:center;
   border-bottom:1px solid #333;z-index:2;flex-wrap:wrap}
 header b{color:#fff} button{background:#2d2d2d;color:#eee;border:1px solid #555;border-radius:4px;
   padding:4px 10px;cursor:pointer} button:hover{background:#3a3a3a}
 #bar{width:220px;height:8px;background:#333;border-radius:4px;overflow:hidden}
 #bar div{height:100%;background:#4caf50}
 main{display:flex;gap:16px;padding:12px 14px;align-items:flex-start}
 #scout img{width:420px;border:1px solid #333;background:#000}
 table{border-collapse:collapse} th{font-weight:600;font-size:12px;color:#aaa;padding:2px 6px}
 td{padding:4px;vertical-align:top}
 .lvl{font-weight:700;color:#fff;font-size:13px;padding-top:50px}
 .thumb{width:128px;height:128px;background-repeat:no-repeat;background-size:640px 128px;
   background-position:-256px 0;border:2px solid #333;background-color:#000}
 body.strip .thumb{width:320px;height:64px;background-size:320px 64px;background-position:0 0}
 .miss{width:128px;height:128px;display:flex;align-items:center;justify-content:center;text-align:center;
   font-size:11px;color:#999;background:#222;border:2px dashed #444}
 body.strip .miss{width:320px;height:64px}
 select{width:100%;margin-top:3px;background:#222;color:#ddd;border:1px solid #444;font-size:12px}
 .bad .thumb{border-color:#e53935} .bad select{border-color:#e53935;color:#ff8a80}
 #note{width:420px;height:60px;background:#1d1d1d;color:#ddd;border:1px solid #444;margin-top:8px}
 .done{color:#4caf50} .help{font-size:12px;color:#888;margin-top:8px;max-width:420px;line-height:1.5}
 kbd{background:#333;border-radius:3px;padding:0 4px;color:#eee}
</style></head><body>
<header>
 <b>Task 8 QC</b><span id="pos"></span><div id="bar"><div></div></div><span id="count"></span>
 <button id="prev">&larr; Prev</button><button id="next">Done, next &rarr;</button>
 <button id="first">First unreviewed</button><button id="toggle">5 slices</button>
 <button id="save">Save log (CSV)</button>
 <label style="font-size:12px">Load log <input type="file" id="load" accept=".csv"></label>
</header>
<main>
 <div><div id="scout"></div>
  <textarea id="note" placeholder="Note for this case (optional)"></textarea>
  <div class="help">Each stack: leave <b>OK</b> or pick the failure type. Thumbnails show the centre slice
   (<kbd>s</kbd> shows all 5). <kbd>Enter</kbd> or <kbd>&rarr;</kbd> marks the case reviewed and moves on;
   <kbd>&larr;</kbd> goes back. The log autosaves in this browser; use <b>Save log</b> to write the CSV
   (put it in <code>outputs/task8/</code>). Scout: the chosen axial centre slice per level, drawn over the
   crop's &plusmn;30 mm on the midline sagittal T2.</div></div>
 <table id="grid"></table>
</main>
<script>
const DATA = __DATA__;
const KEY = "pahs_qc_" + DATA.run_id;
let st = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;
function save(){ localStorage.setItem(KEY, JSON.stringify(st)); }
function rec(s){ if(!st[s.id]) st[s.id] = {cells:{}, note:"", reviewed:false, at:""}; return st[s.id]; }
function nReviewed(){ return DATA.screens.filter(s => st[s.id] && st[s.id].reviewed).length; }
function render(){
  const s = DATA.screens[i], r = rec(s);
  document.getElementById("pos").innerHTML = "Case <b>" + (i+1) + "</b> / " + DATA.screens.length +
    " &middot; study " + s.study + (r.reviewed ? ' &middot; <span class="done">reviewed</span>' : "");
  const n = nReviewed();
  document.getElementById("count").textContent = n + " reviewed";
  document.querySelector("#bar div").style.width = (100*n/DATA.screens.length) + "%";
  document.getElementById("scout").innerHTML = s.scout ? '<img src="' + s.scout + '">' : "<i>no scout</i>";
  document.getElementById("note").value = r.note || "";
  let h = "<tr><th></th>" + DATA.stacks.map(k => "<th>" + DATA.stack_names[k] + "</th>").join("") + "</tr>";
  for (const lv of DATA.levels){
    h += '<tr><td class="lvl">' + lv.replace("_","-").toUpperCase() + "</td>";
    for (const k of DATA.stacks){
      const c = s.cells[lv][k], id = lv + "|" + k;
      if (c.missing){ h += '<td><div class="miss">missing:<br>' + c.missing + "</div></td>"; continue; }
      const v = r.cells[id] || "OK";
      h += '<td class="' + (v === "OK" ? "" : "bad") + '"><div class="thumb" style="background-image:url(' +
        c.img + ')"></div><select data-id="' + id + '">' +
        ["OK"].concat(DATA.failure_types).map(f => "<option" + (f === v ? " selected" : "") + ">" + f +
        "</option>").join("") + "</select></td>";
    }
    h += "</tr>";
  }
  document.getElementById("grid").innerHTML = h;
  document.querySelectorAll("select").forEach(el => el.onchange = e => {
    rec(s).cells[e.target.dataset.id] = e.target.value; save();
    e.target.parentElement.className = e.target.value === "OK" ? "" : "bad"; });
}
function go(d){ i = Math.max(0, Math.min(DATA.screens.length - 1, i + d)); render(); window.scrollTo(0,0); }
function done(){ const r = rec(DATA.screens[i]); r.reviewed = true; r.at = new Date().toISOString(); save(); go(1); }
document.getElementById("note").oninput = e => { rec(DATA.screens[i]).note = e.target.value; save(); };
document.getElementById("next").onclick = done;
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("first").onclick = () => {
  const k = DATA.screens.findIndex(s => !(st[s.id] && st[s.id].reviewed)); if (k >= 0){ i = k; render(); } };
document.getElementById("toggle").onclick = () => document.body.classList.toggle("strip");
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight" || e.key === "Enter") done();
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "s") document.body.classList.toggle("strip");
});
function csvCell(v){ v = String(v == null ? "" : v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g,'""') + '"' : v; }
document.getElementById("save").onclick = () => {
  const rows = [["screen_id","study_id","source","level","stack","status","note","reviewed","reviewed_at"]];
  for (const s of DATA.screens){
    const r = st[s.id] || {cells:{}, note:"", reviewed:false, at:""};
    for (const lv of DATA.levels) for (const k of DATA.stacks){
      const c = s.cells[lv][k];
      const v = c.missing ? "missing: " + c.missing : (r.cells[lv + "|" + k] || "OK");
      rows.push([s.id, s.study, s.src, lv, k, v, r.note, r.reviewed, r.at]);
    }
  }
  const blob = new Blob([rows.map(x => x.map(csvCell).join(",")).join("\n") + "\n"], {type:"text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "qc_log.csv"; a.click();
};
function parseCSV(t){
  const out = []; let row = [], cur = "", q = false;
  for (let k = 0; k < t.length; k++){
    const ch = t[k];
    if (q){ if (ch === '"'){ if (t[k+1] === '"'){ cur += '"'; k++; } else q = false; } else cur += ch; }
    else if (ch === '"') q = true; else if (ch === ","){ row.push(cur); cur = ""; }
    else if (ch === "\n"){ row.push(cur); out.push(row); row = []; cur = ""; } else if (ch !== "\r") cur += ch;
  }
  if (cur || row.length){ row.push(cur); out.push(row); }
  return out;
}
document.getElementById("load").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => {
    const rows = parseCSV(t), hd = rows.shift();
    const ix = n => hd.indexOf(n);
    st = {};
    for (const x of rows){
      if (x.length < hd.length) continue;
      const id = x[ix("screen_id")];
      if (!st[id]) st[id] = {cells:{}, note: x[ix("note")], reviewed: x[ix("reviewed")] === "true", at: x[ix("reviewed_at")]};
      const v = x[ix("status")];
      if (!v.startsWith("missing")) st[id].cells[x[ix("level")] + "|" + x[ix("stack")]] = v;
    }
    save(); render();
  });
};
render();
</script></body></html>
"""


def write_page(path, screens: list, levels: list, stacks: list, run_id: str) -> Path:
    """screens: list of dicts (id, study, src, scout, cells{level: {stack: {img|missing}}})."""
    data = dict(run_id=run_id, levels=list(levels), stacks=list(stacks), stack_names=STACK_NAMES,
                failure_types=FAILURE_TYPES, screens=screens)
    html = _TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)
