#!/usr/bin/env python3
"""Insieme di sviluppo del primo pilota visivo: N coppie per compito con la stessa domanda e risposte aperte diverse,
verificate contro il disegno (docs/SCHEDA_PILOTA_1.md sul branch claude/pilota-1, §§2, 4, 5.1, 5.3).

Compiti: quadrant, coords, intersections (limite_vl.pilota1). Le chiavi sono `pilota1-sviluppo-<compito>-NNNNN`, con un
prefisso proprio, distinto da quello del corpus (synth-*) e da quello di una futura valutazione. La coppia j di un
compito chiede la cella di bilanciamento j (pilota1.CELLS a rotazione; per coords anche R a rotazione). Si scorrono le
chiavi in ordine e si prende la prima candidata (pilota1.candidates) di quella cella che supera tutti i controlli:
1. l'istanza (scheda §5.1.2) di a e di b non compare nel corpus v4 e non è già usata in questo insieme. Il corpus è
   fatto di training, test e coppie, ricostruiti dalle chiavi del suo manifest;
2. synth_check.check_sample su entrambe le varianti: domanda ok sul layout e nessuna violazione del renderer;
3. un controllo indipendente in più, senza le funzioni che generano le risposte:
   - quadrant: quadrante dal centro in pixel del marcatore rispetto all'origine in pixel;
   - coords: valore letto dalle tacche e dai numeri disegnati (synth_check.axis_value), col sottogruppo numero o
     conteggio;
   - intersections: incroci delle due spezzate disegnate da matplotlib, sui soli segmenti disegnati da entrambe;
4. contratto della coppia (pilota1.pair_contract) e, per quadrant, anche quello storico di scripts/synth_candidate.py;
5. riproducibilità: la variante a si riottiene dalla chiave e ogni PNG si riottiene uguale da un secondo disegno.

Registra chiavi e semi, versione del generatore e del codice, file di font usati dal backend Agg (percorso, sha256, nome
interno, origine, licenza) e versioni delle librerie. Confronta anche un campione di specifiche ricostruite dalle chiavi
con quelle salvate nel primo shard di training v4.

Scrive in --out, che non deve esistere:
- manifest.json, esiti.json e scene.tsv;
- scene/<id>.png;
- tavola.png: alcune coppie affiancate a risoluzione nativa, con domanda e risposte attese.
Esce con 1 se un compito resta senza tutte le coppie o un controllo generale fallisce. Solo in un job CPU
(slurm/pilota1_sviluppo.sbatch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import pilota1, provenance, synth, synth_check  # noqa: E402
from limite_vl.data import iter_shard  # noqa: E402

PREFIX = "pilota1-sviluppo"
SCHEDA = "docs/SCHEDA_PILOTA_1.md sul branch claude/pilota-1, commit 9888c9e (§§2, 3, 4, 5.1, 5.3)"
FONT_FAMILIES = {"DejaVu Sans", "DejaVu Serif"}  # synth._style
LIMITI = [
    "Il checker e i controlli in più leggono il layout disegnato (oggetti di matplotlib, riquadri in pixel, vertici "
    "delle spezzate), non i pixel del PNG.",
    "Per le intersezioni synth_check prende le formule dalla specifica; il conteggio sulle spezzate usa i vertici "
    "disegnati, che vengono dalle stesse formule: l'indipendenza è parziale (scheda §2).",
    "Non verificati: leggibilità a vista di tacche, numeri, lettere e incroci; un grafico che attraversa un numero o il "
    "nome dell'altro grafico; vicinanze ambigue senza sovrapposizione; l'immagine all'ingresso dell'encoder del pilota "
    "(scheda §3).",
    "Le istanze escluse sono quelle del corpus v4 ricostruito dalle chiavi; il dev di synth-v4-candidato-3 e una futura "
    "valutazione vanno confrontati con le istanze registrate qui.",
]


@contextmanager
def capture():
    """Durante un disegno: file di font chiesti dal backend Agg (get_font) e vertici dei grafici (Line2D "curve:*")."""
    from matplotlib.backends import backend_agg

    fonts: list[list[str]] = []
    lines: dict[str, tuple[list[float], list[float]]] = {}
    get_font, layout = backend_agg.get_font, synth._layout

    def spy_font(paths, *args, **kwargs):
        fonts.append([str(p) for p in paths] if isinstance(paths, (list, tuple)) else [str(paths)])
        return get_font(paths, *args, **kwargs)

    def spy_layout(fig, ax, size):
        for line in ax.lines:
            gid = line.get_gid() or ""
            if gid.startswith("curve:"):
                lines[gid.split(":", 1)[1]] = ([float(v) for v in line.get_xdata()], [float(v) for v in line.get_ydata()])
        return layout(fig, ax, size)

    backend_agg.get_font, synth._layout = spy_font, spy_layout
    try:
        yield fonts, lines
    finally:
        backend_agg.get_font, synth._layout = get_font, layout


def draw(spec: dict) -> tuple[bytes, dict, list[list[str]], dict]:
    with capture() as (fonts, lines):
        image, layout = synth.render(spec, layout=True)
    return synth.png_bytes(image), layout, fonts, lines


def corpus_instances(corpus: Path) -> tuple[set[str], dict]:
    """Istanze delle scene coord e function del corpus (training, test e coppie), ricostruite dalle chiavi come in
    scripts/synth_render.py."""
    man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    version = int(man["generator_version"])
    n = {name: int(man["args"][name]) for name in ("train", "test", "pairs")}
    fam = synth.FAMILIES
    digests: set[str] = set()
    counts: Counter = Counter()
    for fmt, total in (("synth-{:07d}", n["train"]), ("synth-test-{:05d}", n["test"])):
        for i in range(total):
            f = fam[i % len(fam)]
            if f in ("coord", "function"):
                digests.add(pilota1.instance_digest(synth.make_spec(fmt.format(i), f, version)))
                counts[f] += 1
    for i in range(n["pairs"]):
        f = fam[i % len(fam)]
        if f not in ("coord", "function"):
            continue
        for attempt in range(20):
            cf = synth.counterfactual(synth.make_spec(f"synth-pair-{i:05d}/{attempt}", f, version))
            if cf is None or cf[3] == cf[4]:
                continue
            digests.update(pilota1.instance_digest(s) for s in cf[:2])
            counts[f"{f} (coppie)"] += 2
            break
    return digests, {"cartella": str(corpus), "versione": version, **n, "scene_coord_function": dict(counts),
                     "istanze_distinte": len(digests)}


def shard_sample(corpus: Path, version: int, n: int) -> dict:
    """Le prime n specifiche del primo shard di training, salvate dal render, contro quelle ricostruite dalle chiavi."""
    tar = sorted((corpus / "train").glob("synth-train-*.tar"))[0]
    same, different = 0, []
    records = iter_shard(tar)
    try:
        for key, files in records:
            meta = json.loads(files["json"])
            rebuilt = json.loads(json.dumps(synth.make_spec(key, meta["family"], version)))
            if rebuilt == meta["spec"]:
                same += 1
            else:
                different.append(key)
            if same + len(different) >= n:
                break
    finally:
        records.close()
    return {"shard": str(tar), "confrontate": same + len(different), "uguali": same, "diverse": different[:10]}


def label_of(question: str) -> str:
    return re.search(r"point (\w+)\?$", question).group(1)


def independent(task: str, qa: dict, layout: dict, lines: dict) -> dict:
    """Controllo in più sulla risposta, senza le funzioni del generatore che la producono."""
    if task == "quadrant":
        q, margin, why = pilota1.quadrant_from_pixels(layout, label_of(qa["q"]))
        return {"metodo": "centro in pixel del marcatore rispetto all'origine in pixel", "risposta": q,
                "scarto_dagli_assi": round(margin, 3), "ok": q == qa["answer"], "motivo": why}
    if task == "coords":
        label = label_of(qa["q"])
        mark = [it for it in layout["items"] if it["gid"] == f"point:{label}" and it["kind"] == "marker"][0]
        cx, cy = (mark["bbox"][0] + mark["bbox"][2]) / 2, (mark["bbox"][1] + mark["bbox"][3]) / 2
        (vx, wx), (vy, wy) = synth_check.axis_value(layout, "x", cx), synth_check.axis_value(layout, "y", cy)
        read = f"({vx}, {vy})" if vx is not None and vy is not None else None
        return {"metodo": "tacche e numeri disegnati sotto il centro in pixel del marcatore (synth_check.axis_value)",
                "risposta": read, "lettura": pilota1.coords_reading(layout, label), "ok": read == qa["answer"],
                "motivo": "; ".join(w for w in (wx, wy) if w)}
    names = re.search(r"graphs of (\w+) and (\w+) intersect", qa["q"]).groups()
    if any(name not in lines for name in names):
        return {"metodo": "incroci delle spezzate disegnate", "risposta": None, "ok": False, "motivo": "spezzata mancante"}
    (xf, yf), (xg, yg) = lines[names[0]], lines[names[1]]
    count, xs, why = pilota1.polyline_crossings(xf, yf, xg, yg)
    gap = pilota1.min_gap_px(xf, yf, yg, layout["transform"]) if count == 0 else None
    angles = pilota1.crossing_angles_px(xf, yf, yg, layout["transform"]) if count else []
    return {"metodo": "incroci delle spezzate disegnate da matplotlib, sui segmenti disegnati da entrambe",
            "risposta": None if count is None else str(count), "ascisse": [round(x, 3) for x in xs],
            "vertici": len(xf), "ok": count is not None and str(count) == qa["answer"], "motivo": why,
            "distanza_minima_px": None if gap is None else round(gap, 1),
            "angoli_incrocio_gradi": [round(a, 1) for a in angles]}


def layout_facts(layout: dict, qa: dict) -> dict:
    """Misure in pixel sul layout disegnato che servono a giudicare la leggibilità (non la decidono): testo più basso,
    tacca più corta (sporge per metà da ciascun lato dell'asse), dimensione del marcatore del punto chiesto."""
    boxes = {kind: [it["bbox"] for it in layout["items"] if it["kind"] == kind] for kind in ("text", "tick")}
    facts = {"testo_min_px": round(min(b[3] - b[1] for b in boxes["text"]), 1) if boxes["text"] else None,
             "tacche": len(boxes["tick"]),
             "tacca_min_px": round(min(max(b[2] - b[0], b[3] - b[1]) for b in boxes["tick"]), 1) if boxes["tick"] else None}
    m = re.search(r"point (\w+)\?$", qa["q"])
    if m:
        mark = [it["bbox"] for it in layout["items"] if it["gid"] == f"point:{m.group(1)}" and it["kind"] == "marker"]
        facts["marcatore_px"] = round(mark[0][2] - mark[0][0], 1) if mark else None
    return facts


def verify(task: str, key: str, cand: dict, version: int, corpus: set[str], used: set[str], historical) -> tuple:
    """(varianti verificate, contratti) oppure (None, motivo dello scarto)."""
    a, b = cand["a"], cand["b"]
    da, db = pilota1.instance_digest(a), pilota1.instance_digest(b)
    if da in corpus or db in corpus:
        return None, "istanza nel corpus v4"
    if da in used or db in used or da == db:
        return None, "istanza già usata nell'insieme"
    again = synth.make_spec(key, pilota1.FAMILY[task], version)
    if pilota1.FAMILY[task] == "coord":
        again["line"] = None
    if again != a:
        return None, "variante a non riprodotta dalla chiave"
    out = {}
    for name, spec, answer in (("a", a, cand["answer_a"]), ("b", b, cand["answer_b"])):
        qa = {"type": task, "q": cand["q"], "answer": answer}
        png, layout, fonts, lines = draw(spec)
        if draw(spec)[0] != png:
            return None, "PNG non riprodotto da un secondo disegno"
        sample = synth_check.check_sample({"spec": spec, "pair": qa}, layout)
        if not sample["verified"]:
            q = sample["questions"][0]
            kinds = sorted({v["kind"] for v in sample["violations"]})
            return None, f"checker: {q['status']}" + (f", violazioni {kinds}" if kinds else "")
        extra = independent(task, qa, layout, lines)
        if not extra["ok"]:
            return None, "controllo indipendente discorde"
        out[name] = {"spec": spec, "qa": qa, "png": png, "layout": layout, "fonts": fonts, "sample": sample,
                     "independent": extra, "digest": da if name == "a" else db}
    contract = pilota1.pair_contract(task, a, b, out["a"]["qa"], out["b"]["qa"], out["a"]["png"], out["b"]["png"])
    old = None
    if task == "quadrant":
        meta = {v: {"spec": out[v]["spec"], "pair": {"id": key, "variant": v, "q": cand["q"], "type": task,
                                                     "options": None, "answer": out[v]["qa"]["answer"]}} for v in "ab"}
        old = historical(meta["a"], meta["b"], out["a"]["png"], out["b"]["png"])
    if contract or old:
        return None, "contratto"
    return (out, contract, old), ""


def font_records(paths: set[str]) -> list[dict]:
    import matplotlib
    from matplotlib import ft2font

    data = Path(matplotlib.get_data_path()).resolve()
    out = []
    for path in sorted(paths):
        p = Path(path)
        font = ft2font.FT2Font(str(p))
        wheel = p.resolve().is_relative_to(data)
        lic = [p.parent / "LICENSE_DEJAVU"] if wheel else [Path("/usr/share/doc/fonts-dejavu-core/copyright"),
                                                            Path("/usr/share/doc/fonts-dejavu-extra/copyright")]
        out.append({"percorso": str(p), "sha256": provenance.sha256_file(p), "byte": p.stat().st_size,
                    "famiglia": font.family_name, "stile": font.style_name, "postscript": font.postscript_name,
                    "origine": "wheel di matplotlib (mpl-data/fonts/ttf)" if wheel else "fuori dal wheel di matplotlib",
                    "licenza": [license_entry(x) for x in lic if x.is_file()]})
    return out


def license_entry(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    head = [line.strip() for line in text.splitlines() if line.strip()][:3]
    return {"file": str(path), "sha256": provenance.sha256_file(path), "byte": path.stat().st_size, "inizio": head}


def environment() -> dict:
    import importlib.metadata as md

    import fontTools
    import matplotlib
    import numpy
    import PIL
    from matplotlib import ft2font

    dist = md.distribution("matplotlib")
    licenses = [Path(dist.locate_file(f)) for f in dist.files or [] if "LICENSE" in f.name.upper()]
    return {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": numpy.__version__,
            "pillow": PIL.__version__, "fonttools": fontTools.version, "freetype": ft2font.__freetype_version__,
            "backend": matplotlib.get_backend(), "mpl_data": matplotlib.get_data_path(),
            "mpl_cache": matplotlib.get_cachedir(),
            "rc": {k: matplotlib.rcParams[k] for k in ("text.hinting", "text.hinting_factor", "text.antialiased",
                                                       "lines.antialiased")},
            "licenze_matplotlib": [license_entry(p) for p in sorted(licenses) if p.is_file()]}


def change_text(task: str, change: dict) -> str:
    if task == "intersections":
        return f"{change['grafico']}: {change['coefficiente']} {change['da']} -> {change['a']}"
    return f"{change['punto']}: {change['coordinata']} {change['da']} -> {change['a']}"


def tavola(out: Path, chosen: list[dict], font_path: str) -> dict:
    """Coppie affiancate a risoluzione nativa, con compito, cambio, domanda e risposte attese."""
    from PIL import Image, ImageDraw, ImageFont

    big, small = ImageFont.truetype(font_path, 20), ImageFont.truetype(font_path, 16)
    rows = []
    for p in chosen:
        images = [Image.open(out / v["png"]["file"]).convert("RGB") for v in p["varianti"]]
        top, gap = 70, 24
        height = max(im.height for im in images)
        row = Image.new("RGB", (sum(im.width for im in images) + gap * 3, top + height + 34), "white")
        pen = ImageDraw.Draw(row)
        pen.text((gap, 8), f"{p['compito']}   {p['coppia']}   cambio {p['cambio_testo']}", fill=(90, 90, 90), font=small)
        pen.text((gap, 34), p["domanda"], fill="black", font=big)
        x = gap
        for v, im in zip(p["varianti"], images):
            row.paste(im, (x, top))
            pen.rectangle([x - 1, top - 1, x + im.width, top + im.height], outline=(170, 170, 170))
            pen.text((x, top + height + 6), f"{v['variante']}: {v['domanda']['risposta']}    {v['scena']}",
                     fill=(0, 0, 150), font=small)
            x += im.width + gap
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 12 * len(rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 12
    path = out / "tavola.png"
    provenance.refuse_existing(path)
    sheet.save(path, optimize=True)
    return {"file": "tavola.png", "coppie": [p["coppia"] for p in chosen], "dimensioni": list(sheet.size),
            "sha256": provenance.sha256_file(path), "font": font_path}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="cartella nuova dell'insieme")
    ap.add_argument("--coppie", type=int, default=10, help="coppie per compito")
    ap.add_argument("--versione", type=int, default=synth.GENERATOR_VERSION, choices=synth.VERSIONS)
    ap.add_argument("--max-chiavi", type=int, default=20000, help="chiavi provate al più per una coppia")
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/shards/synth/v4", help="corpus v4 (manifest e shard)")
    ap.add_argument("--campione-shard", type=int, default=200)
    ap.add_argument("--tavola", type=int, default=2, help="coppie per compito nella tavola")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_sviluppo.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    from synth_candidate import pair_contract as historical  # noqa: E402  (scripts/, contratto delle coppie storiche)

    t0 = time.time()
    problems: list[str] = []
    corpus, corpus_info = corpus_instances(args.corpus)
    sample = shard_sample(args.corpus, corpus_info["versione"], args.campione_shard)
    if sample["diverse"] or not sample["confrontate"]:
        problems.append(f"specifiche del corpus non riprodotte dalle chiavi: {sample['diverse']}")
    print(f"corpus: {corpus_info['istanze_distinte']} istanze; campione dello shard {sample['uguali']} su "
          f"{sample['confrontate']} uguali ({time.time() - t0:.0f} s)", flush=True)

    (args.out / "scene").mkdir(parents=True)
    used: set[str] = set()
    pairs: list[dict] = []
    fonts_used: set[str] = set()
    font_lists: set[tuple[str, ...]] = set()
    discards: dict[str, Counter] = defaultdict(Counter)
    tried: Counter = Counter()
    for task in pilota1.TASKS:
        cells, k = pilota1.CELLS[task], 0
        for j in range(args.coppie):
            want = cells[j % len(cells)]
            want_r = pilota1.COORD_RADII[j % len(pilota1.COORD_RADII)] if task == "coords" else None
            found, start = None, k
            while found is None and k - start < args.max_chiavi:
                key = f"{PREFIX}-{task}-{k:05d}"
                k += 1
                seen = False
                for cand in pilota1.candidates(task, key, args.versione):
                    if cand["cell"] != want or (want_r is not None and cand["R"] != want_r):
                        continue
                    seen = True
                    result, why = verify(task, key, cand, args.versione, corpus, used, historical)
                    if result is None:
                        discards[task][why] += 1
                        continue
                    found = (key, cand, *result)
                    break
                if not seen:
                    discards[task]["nessuna candidata nella cella"] += 1
            tried[task] = k
            if found is None:
                problems.append(f"{task}: coppia {j} della cella {want} (R {want_r}) non trovata in {args.max_chiavi} chiavi")
                continue
            key, cand, variants, contract, old = found
            pair_id = f"{PREFIX}-{task}-{j:02d}"
            record = {"coppia": pair_id, "compito": task, "split": "sviluppo", "chiave": key,
                      "semi": {"scena": pilota1.seed_of(key), "domande": pilota1.seed_of(key + "/qa"),
                               "coppia": pilota1.seed_of(key + "/pilota1")},
                      "cella": list(want), "R": cand["R"], "cambio": cand["change"],
                      "cambio_testo": change_text(task, cand["change"]), "domanda": cand["q"],
                      "transizione": f"{cand['answer_a']} -> {cand['answer_b']}", "contratto": contract,
                      "contratto_storico": old, "varianti": []}
            for name in "ab":
                v = variants[name]
                scene_id = f"{pair_id}-{name}"
                png_path = args.out / "scene" / f"{scene_id}.png"
                provenance.refuse_existing(png_path)
                png_path.write_bytes(v["png"])
                primary = sorted({paths[0] for paths in v["fonts"]})
                fonts_used.update(primary)
                font_lists.update(tuple(paths) for paths in v["fonts"])
                q = v["sample"]["questions"][0]
                record["varianti"].append({
                    "variante": name, "scena": scene_id, "spec": v["spec"],
                    "domanda": {"tipo": task, "testo": cand["q"], "risposta": v["qa"]["answer"], "formato": "aperta"},
                    "png": {"file": f"scene/{scene_id}.png", "sha256": hashlib.sha256(v["png"]).hexdigest(),
                            "byte": len(v["png"]), "dimensioni": v["layout"]["size"], "riprodotto": True},
                    "istanza": pilota1.instance(v["spec"]), "istanza_sha256": v["digest"],
                    "checker": {"stato": q["status"], "atteso": q["expected"], "motivo": q["why"],
                                "violazioni": v["sample"]["violations"], "verificato": v["sample"]["verified"]},
                    "indipendente": v["independent"], "misure_layout": layout_facts(v["layout"], v["qa"]), "font": primary,
                    "stile": {k2: v["spec"][k2] for k2 in ("font_family", "font", "lw", "width", "height")}})
                used.add(v["digest"])
            pairs.append(record)
            print(f"{pair_id}: {key} cella {want} {record['transizione']} ({record['cambio_testo']})", flush=True)

    fonts = font_records(fonts_used)
    for f in fonts:
        if f["famiglia"] not in FONT_FAMILIES:
            problems.append(f"font inatteso: {f['famiglia']} {f['stile']} ({f['percorso']})")
    results = {}
    for task in pilota1.TASKS:
        ps = [p for p in pairs if p["compito"] == task]
        vs = [v for p in ps for v in p["varianti"]]
        results[task] = {
            "coppie": len(ps), "richieste": args.coppie, "varianti": len(vs),
            "verificate_dal_checker": sum(v["checker"]["verificato"] for v in vs),
            "controllo_indipendente_concorde": sum(v["indipendente"]["ok"] for v in vs),
            "contratto_ok": sum(not p["contratto"] for p in ps),
            "contratto_storico_ok": sum(not p["contratto_storico"] for p in ps) if task == "quadrant" else None,
            "domande": sorted({p["domanda"] for p in ps}),
            "risposte_a": dict(Counter(p["varianti"][0]["domanda"]["risposta"] for p in ps)),
            "risposte_b": dict(Counter(p["varianti"][1]["domanda"]["risposta"] for p in ps)),
            "celle": dict(Counter("/".join(map(str, p["cella"])) for p in ps)),
            "R": dict(Counter(str(p["R"]) for p in ps)),
            "transizioni": dict(Counter(p["transizione"] for p in ps)),
            "lettura_coords": dict(Counter(f"{v['indipendente']['lettura']['x']}/{v['indipendente']['lettura']['y']}"
                                           for v in vs)) if task == "coords" else None,
            "stili": dict(Counter(v["stile"]["font_family"] for v in vs)),
            "testo_min_px": min((v["misure_layout"]["testo_min_px"] for v in vs if v["misure_layout"]["testo_min_px"]),
                                default=None),
            "tacca_min_px": min((v["misure_layout"]["tacca_min_px"] for v in vs if v["misure_layout"]["tacca_min_px"]),
                                default=None),
            "distanza_min_px_senza_incroci": min((v["indipendente"].get("distanza_minima_px") for v in vs
                                                  if v["indipendente"].get("distanza_minima_px") is not None), default=None),
            "angolo_min_incrocio_gradi": min((a for v in vs for a in v["indipendente"].get("angoli_incrocio_gradi", [])),
                                             default=None),
            "chiavi_provate": tried[task], "scarti": dict(discards[task])}
    chosen = [p for task in pilota1.TASKS for p in [q for q in pairs if q["compito"] == task][:args.tavola]]
    import matplotlib

    sheet = tavola(args.out, chosen, str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")) if chosen else None
    code = provenance.code_identity(ROOT)
    files = {name: provenance.sha256_file(ROOT / name) for name in (
        "src/limite_vl/synth.py", "src/limite_vl/synth_check.py", "src/limite_vl/pilota1.py",
        "scripts/pilota1_sviluppo.py", "scripts/synth_candidate.py", "src/limite_vl/provenance.py")}
    ok = not problems and all(r["coppie"] == args.coppie for r in results.values())
    manifest = {
        "nome": args.out.name, "split": "sviluppo", "job_id": os.environ.get("SLURM_JOB_ID"),
        "scopo": "insieme di sviluppo del primo pilota visivo: coppie con la stessa domanda e risposte aperte diverse",
        "scheda": SCHEDA, "esito": "conforme" if ok else "non conforme", "problemi": problems,
        "generatore": {"modulo": "limite_vl.synth", "versione": args.versione, "default": synth.GENERATOR_VERSION},
        "codice": {**code, "sha256": files}, "ambiente": environment(), "font": fonts,
        "font_liste_richieste": [list(x) for x in sorted(font_lists)],
        "separazione": {"prefisso_chiavi": f"{PREFIX}-", "split": "sviluppo",
                        "regola": "una scena è esclusa se l'istanza di a o di b (pilota1.instance, scheda §5.1.2) "
                                  "compare nel corpus v4 o è già usata qui; una futura valutazione va costruita con un "
                                  "altro prefisso ed esclude le istanze elencate qui",
                        "corpus": corpus_info, "campione_shard": sample,
                        "istanze_sha256": sorted(v["istanza_sha256"] for p in pairs for v in p["varianti"])},
        "regole": {"celle": {t: ["/".join(map(str, c)) for c in pilota1.CELLS[t]] for t in pilota1.TASKS},
                   "R_coords": list(pilota1.COORD_RADII), "max_chiavi": args.max_chiavi,
                   "una_domanda_per_scena": True, "risposte": "aperte, senza opzioni"},
        "limiti": LIMITI, "esiti": results, "tavola": sheet, "coppie": pairs,
        "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    provenance.write_new_json(args.out / "esiti.json", {"esito": manifest["esito"], "problemi": problems,
                                                        "esiti": results, "font": fonts})
    tsv = args.out / "scene.tsv"
    provenance.refuse_existing(tsv)
    with open(tsv, "w", encoding="utf-8") as fh:
        fh.write("coppia\tvariante\tscena\tcompito\tchiave\tseme\tR\tcambio\tdomanda\trisposta\tindipendente\t"
                 "checker\tfont_family\tpng_sha256\tistanza_sha256\n")
        for p in pairs:
            for v in p["varianti"]:
                fh.write("\t".join(str(x) for x in (
                    p["coppia"], v["variante"], v["scena"], p["compito"], p["chiave"], p["semi"]["scena"], p["R"],
                    p["cambio_testo"], v["domanda"]["testo"], v["domanda"]["risposta"], v["indipendente"]["risposta"],
                    v["checker"]["stato"], v["stile"]["font_family"], v["png"]["sha256"], v["istanza_sha256"])) + "\n")
    for task, r in results.items():
        print(f"{task}: {r['coppie']}/{r['richieste']} coppie, checker {r['verificate_dal_checker']}/{r['varianti']}, "
              f"indipendente {r['controllo_indipendente_concorde']}/{r['varianti']}, contratto {r['contratto_ok']}/"
              f"{r['coppie']}, chiavi {r['chiavi_provate']}, scarti {r['scarti']}", flush=True)
    for f in fonts:
        print(f"font: {f['famiglia']} {f['stile']} {f['percorso']} sha256 {f['sha256'][:16]}… ({f['origine']})")
    print(f"ESITO: {manifest['esito']}; problemi: {problems or 'nessuno'} -> {args.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
