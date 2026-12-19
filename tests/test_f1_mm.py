#!/usr/bin/env python3
"""Test del mix F1 multimodale (limite_vl.mm_mix, mm_punteggio e il suo ingresso scripts/f1_mm_punteggio.py,
tolleranza e nomi di mm_correttore, recupera del supplemento), senza torch e senza dati esterni."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from PIL import Image  # noqa: E402

from limite_vl import f1_correttore, f1_dati, f1_mix, mm_correttore, mm_punteggio  # noqa: E402
from limite_vl import mm_campione as M  # noqa: E402
from limite_vl import mm_mix as X  # noqa: E402

FALLITI = []


def controlla(nome: str, cond: bool, dettaglio="") -> None:
    print(("ok  " if cond else "NO  ") + nome + (f" ({dettaglio})" if dettaglio and not cond else ""))
    if not cond:
        FALLITI.append(nome)


def errore(f, *a, tipo=ValueError):
    try:
        f(*a)
    except tipo as e:
        return str(e) or type(e).__name__
    return None


# ---------------------------------------------------------------- piano
v = X.verifica_piano()
controlla("piano: 8.651 grafici, 8.651 formule, 5.768 pagine col campione 32078; 1.153/1.153/769 coppie", v["ok"], v)
conti = X.conti_piano()
controlla("piano: sviluppo nuovo 240 + 120 per famiglia, più 12 + 8 del campione",
          all(conti[f]["nuovi"]["sviluppo-stili-noti"] == 240 and conti[f]["nuovi"]["sviluppo-stile-nuovo"] == 120
              and conti[f]["campione"]["sviluppo-stili-noti"] == 12 and conti[f]["campione"]["sviluppo-stile-nuovo"] == 8
              for f in M.MODULI), conti)
controlla("piano: stesse celle e strati del campione 32078",
          [(c.famiglia, c.genere, c.nome, c.strati) for c in X.PIANO_MIX] == [(c.famiglia, c.genere, c.nome, c.strati) for c in M.PIANO])
controlla("quote: 57.676 = 34.606 + 8.651 + 8.651 + 5.768", sum(X.QUOTE_FAMIGLIE.values()) == X.ESPOSIZIONI == 57676)

# flussi del campione invariati dopo la generalizzazione
c32, _ = M.flussi(20261203)
controlla("flussi senza argomenti: assegnazione del campione 32078 identica (49103ffb…)",
          M.sha256_testo(M.assegnazione_json(c32)).startswith("49103ffb667264e3"))
escl = {k for c in c32 for k in c["chiavi"]}
piccolo = tuple(M.Cella(c.famiglia, c.genere, c.nome, tuple(min(q, 2) for q in c.quote), c.strati) for c in X.PIANO_MIX)
cm, cc = M.flussi(X.SEME_MIX, piano=piccolo, riserva=X.RISERVA_MIX, prefisso=X.PREFISSO, cifre=X.CIFRE, chiavi_escluse=escl)
controlla("flussi del mix: prefisso mm1-, cinque cifre, nessuna chiave del campione",
          all(c["istanza"].startswith("mm1-") and c["istanza"][-5:].isdigit() for c in cm)
          and not any(k in escl for c in cm for k in c["chiavi"]) and all("chiave_esclusa" in x for x in cc.values()))
cm2, _ = M.flussi(X.SEME_MIX, piano=piccolo, riserva=X.RISERVA_MIX, prefisso=X.PREFISSO, cifre=X.CIFRE, chiavi_escluse=escl)
controlla("flussi del mix riproducibili", M.assegnazione_json(cm) == M.assegnazione_json(cm2))

# ---------------------------------------------------------------- geometria
righe = []
for o, n, comp in (("pilota1-31880", 40, "coord/quadrant"), ("lettere-1", 20, "coord/pair_lr"),
                   ("elenco-lettere-1", 6, "coord/elenco"), ("f1-proiettore-1", 300, None), ("elenco-ampio-1", 30, "coord/elenco")):
    for i in range(n):
        coppia = f"{o}-c{i // 2}" if o in X.ORIGINI_GEOMETRIA_INTERE else None
        righe.append({"scena": f"{o}-{i}", "origine": o, "coppia": coppia, "compito": comp or ("coord/count", "polygon/count", "shapes/count")[i % 3]})
tenute, info = X.sottocampione_geometria(righe, quota=200)
controlla("geometria: quota esatta, origini a coppie intere, compiti conservati",
          len(tenute) == 200 and info["intere"] == {"pilota1-31880": 40, "lettere-1": 20, "elenco-lettere-1": 6}
          and info["coppie_intere"] and info["compiti_dopo"] == info["compiti_prima"], info)
controlla("geometria: ridotte con la stessa frazione per strato (resti più grandi)",
          all(abs(v["dopo"] - v["prima"] * info["frazione_ridotte"]) < 1 for v in info["per_strato"].values()), info["per_strato"])
controlla("geometria: riproducibile", [r["scena"] for r in X.sottocampione_geometria(righe, quota=200)[0]] == [r["scena"] for r in tenute])
controlla("resti più grandi: somma e proporzioni", X.resti_piu_grandi({"a": 1, "b": 1, "c": 1}, 10) in
          ({"a": 4, "b": 3, "c": 3}, {"a": 3, "b": 4, "c": 3}, {"a": 3, "b": 3, "c": 4}))

# ---------------------------------------------------------------- quadranti
controlla("quadrante del punto", [X.quadrante(0.2, 0.2), X.quadrante(0.7, 0.3), X.quadrante(0.3, 0.6), X.quadrante(0.5, 0.5)]
          == ["alto-sinistra", "alto-destra", "basso-sinistra", "basso-destra"])
q = X.quote_quadranti(1410, Counter({"alto-sinistra": 6, "basso-sinistra": 4}), "pagine/cella|addestramento")
tot = Counter(q) + Counter({"alto-sinistra": 6, "basso-sinistra": 4})
controlla("quote dei quadranti: totale bilanciato a meno di uno", sum(q.values()) == 1400 and max(tot.values()) - min(tot.values()) <= 1, q)
q = X.quote_quadranti(5, Counter({"alto-sinistra": 2, "alto-destra": 1}), "x")
controlla("quote dei quadranti: già presenti oltre la parte, gli altri si avvicinano",
          q == {"alto-sinistra": 0, "alto-destra": 0, "basso-sinistra": 1, "basso-destra": 1}, q)

# ---------------------------------------------------------------- trainer
controlla("trainer: origini nuove ammesse, coppie riconosciute",
          {"mm-1", "campione-mm-32078"} <= set(f1_dati.ORIGINI) and {"mm-coppie-1", "campione-mm-32078-coppie"} <= set(f1_dati.ORIGINI_COPPIE))
controlla("trainer: pacchetti multimodali fra quelli F1", set(f1_dati.PACCHETTI_MM) <= set(f1_dati.PACCHETTI_F1))
controlla("compiti: gli otto multimodali con la capacità e fuori dalle quote del mix ampio",
          all(f1_mix.CAPACITA_DI[t] == c for t, c in f1_mix.COMPITI_MM.items()) and len(f1_mix.COMPITI_MM) == 8
          and not set(f1_mix.COMPITI_MM) & set(f1_mix.obiettivi()))
controlla("f1_correttore rifiuta i compiti multimodali", errore(f1_correttore.valuta, "grafici/valore", "1", "1") is not None)
with tempfile.TemporaryDirectory() as t:
    sel = Path(t) / "selezione.jsonl"
    base = {"famiglia": "grafici", "compito": "grafici/valore", "capacita": "grafici di dati", "domanda": "d", "risposta": "1",
            "opzioni": None, "sha256": "0" * 64, "dimensioni": [64, 64]}
    rows = [{**base, "scena": "a", "origine": "mm-1", "coppia": None, "variante": None, "membro": "a.png"},
            {**base, "scena": "b-a", "origine": "mm-coppie-1", "coppia": "b", "variante": "a", "membro": "b-a.png"},
            {**base, "scena": "b-b", "origine": "mm-coppie-1", "coppia": "b", "variante": "b", "membro": "b-b.png"}]
    sel.write_text("".join(json.dumps(r) + "\n" for r in rows))
    scenes, cnt = f1_dati.scene_selezione(sel)
    controlla("selezione: righe multimodali lette dal trainer", len(scenes) == 3 and cnt["coppie"] == {"mm-coppie-1": 1})
    sel.write_text("".join(json.dumps({**r, "origine": "mm-1"}) + "\n" for r in rows))
    controlla("selezione: coppia con origine dei singoli rifiutata", errore(f1_dati.scene_selezione, sel) is not None)

# ---------------------------------------------------------------- correttore
V = mm_correttore.valuta
controlla("tolleranza 5%: estremi inclusi, appena fuori respinti",
          [V("numero", x, "42", None, [], 0.05)["esito"] for x in ("44.1", "39.9", "44.1000001", "39.8999999", "42")]
          == ["corretto", "corretto", "errato", "errato", "corretto"])
controlla("tolleranza: gold zero accetta solo zero", [V("numero", x, "0", None, [], 0.05)["esito"] for x in ("0", "0.00", "0.001")]
          == ["corretto", "corretto", "errato"])
controlla("senza tolleranza il confronto resta esatto", V("numero", "42.0001", "42", None, [])["esito"] == "errato")
controlla("tolleranza negativa rifiutata", errore(V, "numero", "1", "1", None, [], -0.1) is not None)
controlla("nome col punto finale («Yemen, Rep.») riconosciuto", V("nome", "Yemen, Rep.", "Yemen, Rep.", ["Yemen, Rep.", "Chad"])["esito"] == "corretto"
          and V("nome", "Chad", "Yemen, Rep.", ["Yemen, Rep.", "Chad"])["esito"] == "errato")
controlla("formula: punto finale tolto da risposta e gold", V("formula", "2\\pi", "2\\pi.")["esito"] == "corretto"
          and V("formula", "x+x", "2x")["esito"] == "errato")
controlla("casi condivisi con la galleria invariati",
          all(V(t, r, g, o, c)["esito"] == e for t, r, g, o, c, e in mm_correttore.CASI_CONDIVISI))

# ---------------------------------------------------------------- punteggio
chiave = [{"id": "A", "compito": "serie", "tipo_risposta": "nome", "risposta": "2000", "opzioni": None,
           "contesto": ["1998", "1999", "2000"], "tolleranza_relativa": None, "sorgente": "plotqa"},
          {"id": "B", "compito": "valore", "tipo_risposta": "numero", "risposta": "40", "opzioni": None, "contesto": [],
           "tolleranza_relativa": 0.05, "sorgente": "plotqa"},
          {"id": "C", "compito": "trascrizione", "tipo_risposta": "formula", "risposta": "x+x", "opzioni": None,
           "contesto": [], "tolleranza_relativa": None, "sorgente": "unimer"}]
P = mm_punteggio.punteggio
oro = [{"id": k["id"], "testo": k["risposta"], "eos": True, "token_generati": 1} for k in chiave]
r = P("supplemento-32090", chiave, oro)
controlla("punteggio: gold 3/3, PlotQA e UniMER separati",
          r["valido"] and r["per_sorgente"]["plotqa"]["corretti"] == 2 and r["per_sorgente"]["unimer"]["corretti"] == 1)
r = P("supplemento-32090", chiave, [{"id": "A", "testo": "1999"}, {"id": "B", "testo": "42"}, {"id": "C", "testo": "2x"}])
controlla("punteggio: altra serie errata, valore entro il 5%, 2x diverso da x+x",
          [x["esito"] for x in r["per_id"]] == ["errato", "corretto", "errato"])
for nome, preds in {"mancante": oro[1:], "duplicato": oro + oro[:1], "inatteso": oro + [{"id": "Z", "testo": "1"}],
                    "campo": [{**oro[0], "risposta": "x"}] + oro[1:], "testo non stringa": [{"id": "A", "testo": None}] + oro[1:]}.items():
    r = P("supplemento-32090", chiave, preds)
    controlla(f"punteggio: ID o campo {nome} → nessuna metrica", not r["valido"] and "per_sorgente" not in r)
controlla("chiave con gold fuori dalle opzioni rifiutata",
          errore(mm_punteggio.verifica_chiave, [{**chiave[0], "risposta": "2005"}]) is not None)
controlla("chiave con tolleranza su un nome rifiutata",
          errore(mm_punteggio.verifica_chiave, [{**chiave[0], "tolleranza_relativa": 0.05}]) is not None)
cop = [{"id": "P", "compito": "grafici/valore", "tipo_risposta": "numero", "risposta": "3", "opzioni": None, "contesto": [],
        "tolleranza_relativa": None, "famiglia": "grafici", "coppia": "k", "variante": "a"},
       {"id": "Q", "compito": "grafici/valore", "tipo_risposta": "numero", "risposta": "5", "opzioni": None, "contesto": [],
        "tolleranza_relativa": None, "famiglia": "grafici", "coppia": "k", "variante": "b"}]
r = P("mm-sviluppo", cop, [{"id": "P", "testo": "3"}, {"id": "Q", "testo": "3"}])
controlla("coppie: corretta solo con entrambe le varianti", r["per_famiglia"]["grafici"]["coppie"]["corretti"] == 0
          and r["per_famiglia"]["grafici"]["corretti"] == 1)

# ---------------------------------------------------------------- ingresso del punteggio sui file del trainer
from limite_vl import pilota1_dati, provenance  # noqa: E402

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    kf = t / "chiave" / "supplemento-32090" / "chiave.jsonl"
    kf.parent.mkdir(parents=True)
    kf.write_text("".join(json.dumps(k) + "\n" for k in chiave), encoding="utf-8")
    uscite = {}
    for nome, preds in (("complete", oro), ("mancante", oro[1:])):
        pilota1_dati.scrivi_predizioni(t / f"{nome}.jsonl", preds)
        uscite[nome] = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/f1_mm_punteggio.py"), "--pacchetto", "supplemento-32090",
             "--chiave", str(t / "chiave"), "--predizioni", str(t / f"{nome}.jsonl"), "--out", str(t / f"{nome}.json")],
            capture_output=True, text=True).returncode
    r = json.loads((t / "complete.json").read_text(encoding="utf-8"))
    controlla("f1_mm_punteggio.py sulle predizioni scritte dal trainer: punteggio di mm_punteggio, sha256, uscita 0",
              uscite["complete"] == 0 and {k: v for k, v in r.items() if k not in ("job_id", "codice", "file")}
              == json.loads(json.dumps(P("supplemento-32090", chiave, oro)))
              and r["file"]["chiave"]["sha256"] == provenance.sha256_file(kf)
              and r["file"]["predizioni"]["sha256"] == provenance.sha256_file(t / "complete.jsonl"), uscite)
    r = json.loads((t / "mancante.json").read_text(encoding="utf-8"))
    controlla("f1_mm_punteggio.py con un ID mancante: valido false, nessuna metrica, uscita 2",
              uscite["mancante"] == 2 and not r["valido"] and "per_sorgente" not in r, uscite)

# ---------------------------------------------------------------- recupera: immagine attesa mancante
import supplemento_indipendente as SI  # noqa: E402
from limite_vl import supplemento as S  # noqa: E402
from limite_vl.processing import to_rgb  # noqa: E402

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    buf = io.BytesIO()
    Image.new("RGB", (120, 40), "white").save(buf, format="PNG")
    png = buf.getvalue()
    prep, _ = S.prepara(png)
    riga = {"sigla": "U01", "id": "unimer-x", "sorgente": "unimer", "provenienza": {"file": "img/x.png"},
            "originale": {"sha256": hashlib.sha256(png).hexdigest()},
            "immagine": {"pixel_sha256": S.pixel_sha(to_rgb(Image.open(io.BytesIO(prep))))},
            "strato": "lineari", "domanda": "d", "gold": "x", "tolleranza_relativa": None}
    (t / "m").mkdir()
    (t / "m" / "manifest.jsonl").write_text(json.dumps(riga) + "\n")
    for nome, membri in (("vuoto", {}), ("pieno", {"img/x.png": png})):
        z = t / f"{nome}.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("altro.txt", "x")
            for k, b in membri.items():
                zf.writestr(k, b)
        (t / "m" / "manifest.json").write_text(json.dumps({"selezione": {"sorgenti": {"unimer": {"zip": {
            "sha256": hashlib.sha256(z.read_bytes()).hexdigest()}}}}}))
        args = argparse.Namespace(manifest=t / "m" / "manifest.jsonl", plotqa=None, unimer_zip=z, uscita=t / f"out-{nome}")
        e = errore(SI.cmd_recupera, args, tipo=SystemExit)
        if nome == "vuoto":
            controlla("recupera: immagine attesa mancante per una fonte richiesta → errore", e is not None and "mancanti" in e, e)
        else:
            controlla("recupera: immagine presente ricostruita senza errori", e is None and (t / "out-pieno" / "U01.png").is_file(), e)

if FALLITI:
    print("falliti:", ", ".join(FALLITI))
    sys.exit(1)
print("falliti: nessuno")
