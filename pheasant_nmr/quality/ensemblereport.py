"""HTML reports of the models of a multi-model file (NMR ensemble).

One model:     the normal report of that model (chain quality or interface report), with the RMSD plot of the ensemble.
Several models: one page with a summary (table of all models, mean and sd, RMSD of every residue) and a button for each model that shows the
               full report of that model, plus a button that shows all the models one below the other; or one file per model (separate=True).
The report of a model is the report ifacekit writes for a single model; this module only collects them.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

from . import htmlreport as hr
from .banner import banner_html
from . import qualityreport as qr
from .ensemble import COLUMNS, parse_models  # noqa: F401  (parse_models is re-exported for the command line)

EXTRA_CSS = """
.etabs{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 14px}
.etabs button{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
.etabs button.on{background:var(--acc,#2c6fbb);color:#fff;border-color:transparent}
iframe.mrep{width:100%;border:1px solid var(--line);border-radius:8px;background:var(--card)}
.mhead{margin:14px 0 4px;font-weight:600}
"""


def _page(args):
    """Report of one model as an HTML string (runs in a worker process)."""
    path, chains, pair, index, n_models, hydrogens = args
    if pair is not None:
        d = hr.collect(path, pair[0], pair[1], None, None, index, hydrogens, True)
        d["kind"] = "experimental"
        d["molstar_url"] = None
        d["pdf"] = None
        html = hr.render(d)
    else:
        d = qr.collect(path, chains, index, False, None, hydrogens, True)
        html = qr.render(d)
    note = (f"<p class='note'><b>Model {index + 1} of {n_models}</b> of the ensemble. The residue plot shows the RMSD over all models; "
            "all other numbers are those of this model.</p>")
    i = html.find("</h1>")
    html = html[:i + 5] + note + html[i + 5:] if i >= 0 else note + html
    return html.replace("<title>", f"<title>model {index + 1} - ", 1)


def pages(path, chains, pair, indices, n_models, hydrogens=False, workers=1):
    jobs = [(path, chains, pair, i, n_models, hydrogens) for i in indices]
    if workers and workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_page, jobs))
    return [_page(j) for j in jobs]


def _summary_html(ens_list, chains, pair):
    out = []
    for e in ens_list:
        cols = [(k, lab) for k, lab in COLUMNS if any(k in r for r in e["models"])]
        av = e["average"]
        rows = [[r["model"]] + [("-" if r.get(k) is None else r.get(k)) for k, _ in cols] for r in e["models"]]
        rows.append(["mean"] + [av.get(k, {}).get("mean", "-") for k, _ in cols])
        rows.append(["sd"] + [av.get(k, {}).get("sd", "-") for k, _ in cols])
        out.append(f"<h3>{hr.esc(e['target'])}: {len(e['models'])} of {e['n_models_in_file']} models</h3>"
                   + hr.table(["model"] + [lab for _, lab in cols], rows))
    res = [r for e in ens_list for r in e["residue_rmsd"]]
    names = list(dict.fromkeys(r["chain"] for r in res))
    if res:
        out.append("<h3 id='plddt'>Backbone RMSD along the sequence</h3>" + hr.plddt_plot(res, names, set(), True, label="backbone RMSD (A)")
                   + "<p class='legend'>Spread of each residue over the models: root-mean-square distance of the backbone atoms (N, CA, C, O) to their mean positions after superposing each chain "
                     "on its least mobile 70% of residues. Scroll over the plot to zoom, drag to pan, and hover to read a residue.</p>")
    return "".join(out)


def combined(path, ens_list, indices, htmls, n_models):
    """One self-contained page: summary, a button for each model and one for all models."""
    name = os.path.basename(path)
    pagemap = {str(i + 1): h for i, h in zip(indices, htmls)}
    data = json.dumps(pagemap).replace("</", "<\\/")
    buttons = ["<button class='on' data-v='sum'>Ensemble summary</button>"] + [f"<button data-v='{i + 1}'>Model {i + 1}</button>" for i in indices]
    if len(indices) > 1:
        buttons.append("<button data-v='all'>All models</button>")
    js = ("(function(){var P=JSON.parse(document.getElementById('pages').textContent),B=document.querySelectorAll('.etabs button'),S=document.getElementById('v-sum'),F=document.getElementById('v-frames');"
          "function fit(f){try{f.style.height=(f.contentDocument.documentElement.scrollHeight+20)+'px'}catch(e){}}"
          "function frame(k,auto){var f=document.createElement('iframe');f.className='mrep';f.style.height='calc(100vh - 150px)';f.srcdoc=P[k];if(auto)f.onload=function(){fit(f);setTimeout(function(){fit(f)},600)};return f}"
          "function show(v){B.forEach(function(b){b.classList.toggle('on',b.dataset.v===v)});F.innerHTML='';S.hidden=v!=='sum';F.hidden=v==='sum';"
          "if(v==='sum')return;if(v==='all'){Object.keys(P).forEach(function(k){var h=document.createElement('div');h.className='mhead';h.textContent='Model '+k;F.appendChild(h);F.appendChild(frame(k,true))})}else F.appendChild(frame(v,false))}"
          "B.forEach(function(b){b.onclick=function(){show(b.dataset.v)}});window.addEventListener('resize',function(){F.querySelectorAll('iframe').forEach(fit)})})();")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{hr.esc(name)} ensemble report</title><style>{hr.CSS}{EXTRA_CSS}</style></head><body><main>"
            + banner_html() + f"<h1>{hr.esc(name)} <span class='tag'>{n_models} models</span></h1>"
            + "<p class='note'>NMR ensemble. Choose Ensemble summary (every model in one table, mean and standard deviation, RMSD of every residue), a single model (its full report) "
              "or All models (the reports one below the other).</p>"
            + "<div class='etabs'>" + "".join(buttons) + "</div>"
            + "<section id='v-sum'>" + _summary_html(ens_list, None, None) + "</section><div id='v-frames' hidden></div>"
            + f"<script type='application/json' id='pages'>{data}</script><script>{js}</script></main></body></html>")


def build(path, ens_list, out_path, chains=None, pair=None, indices=None, separate=False, hydrogens=False, workers=1):
    """Write the HTML of the chosen models (indices counted from 0). Returns the list of files written."""
    n = ens_list[0]["n_models_in_file"]
    indices = list(range(1)) if indices is None else list(indices)
    htmls = pages(path, chains, pair, indices, n, hydrogens, workers)
    if len(indices) == 1:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(htmls[0])
        return [out_path]
    base = out_path[:-5] if out_path.lower().endswith(".html") else out_path
    if separate:
        files = []
        for i, h in zip(indices, htmls):
            f = f"{base}_model{i + 1:02d}.html"
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(h)
            files.append(f)
        return files
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(combined(path, ens_list, indices, htmls, n))
    return [out_path]
