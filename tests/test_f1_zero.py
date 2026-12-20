#!/usr/bin/env python3
"""Test CPU del confronto F1 da zero: preparazione (scripts/f1_zero.py), regola di calibrazione e costo
(scripts/f1_zero_calibrazione.py), punteggio dell'elenco (limite_vl.f1_valutazione) e decisione
(scripts/f1_zero_punteggio.py), su scene disegnate dal generatore v4 e su dati finti.
- verifica_scena: stessi byte, stessi pixel con byte diversi, disegno diverso, scena non idonea;
- elenco sulle coppie con le lettere: solo coppie intere (una variante alterata scarta la coppia), gold diversi fra le
  varianti, scene e coppie proprie con gli stessi PNG;
- elenco sul mix ampio: ordine di sha256 del seme, quota rispettata, chiavi non coord scartate;
- sviluppo dell'elenco: istanze di training escluse, pacchetto cieco con la chiave a parte e controlli superati;
- controlli del mix: un elenco su un'immagine fuori dal mix è segnalato;
- calibrazione: fattore in banda, conferma, seconda correzione; rapporto delle mediane nella finestra; costo a blocchi;
- punteggio dell'elenco (sequenza, insieme, lettere trovate e in più, coppie delle lettere) e regola di decisione.
Usa torch solo per importare il trainer (scripts/f1_zero_calibrazione.py)."""
from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_zero as Z  # noqa: E402
import f1_zero_calibrazione as C  # noqa: E402
import f1_zero_punteggio as P  # noqa: E402
import pilota1_sviluppo as base  # noqa: E402
from limite_vl import elenco, lettere, pilota1, synth  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def ricodifica(png: bytes) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(out, format="PNG", compress_level=1)
    return out.getvalue()


def chiavi_coord(n: int, idonee: bool | None = None) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        k = f"synth-{i:07d}"
        i += 4  # indici con famiglia coord
        if idonee is None or elenco.idonea(synth.make_spec(k, "coord", 4)) == idonee:
            out.append(k)
    return out


def test_verifica_scena():
    k_ok, k_other = chiavi_coord(2, True)
    s = synth.make_spec(k_ok, "coord", 4)
    png = base.draw(s)[0]
    res, why = Z.verifica_scena(s, png)
    check("verifica_scena: stessi byte", res is not None and res["confronto"] == "byte" and res["gold"] == elenco.gold(s), why)
    res, why = Z.verifica_scena(s, ricodifica(png))
    check("verifica_scena: byte diversi, stessi pixel", res is not None and res["confronto"] == "pixel", why)
    other = base.draw(synth.make_spec(k_other, "coord", 4))[0]
    check("verifica_scena: disegno diverso", Z.verifica_scena(s, other) == (None, "disegno diverso dall'immagine"))
    bad = synth.make_spec(chiavi_coord(1, False)[0], "coord", 4)
    check("verifica_scena: non idonea", Z.verifica_scena(bad, b"") == (None, "non idonea"))


def coppie_lettere(n: int) -> tuple[list[dict], dict[str, dict], dict[str, bytes]]:
    records, rows, pngs, k = [], {}, {}, 0
    while len(records) < n:
        key = f"lettere-test-{k:05d}"
        k += 1
        cand = next(lettere.candidates("pair_lr", key), None)
        if cand is None:
            continue
        pid = f"lettere1-addestramento-pair_lr-{len(records):04d}"
        rec = {"coppia": pid, "compito": "pair_lr", "istanza_sha256": pilota1.instance_digest(cand["a"]), "varianti": []}
        for name, sp, ans in (("a", cand["a"], cand["answer_a"]), ("b", cand["b"], cand["answer_b"])):
            scene = f"{pid}-{name}"
            png = base.draw(sp)[0]
            pngs[scene] = png
            rows[scene] = {"scena": scene, "sha256": Z.fc.sha(png), "dimensioni": [1, 1]}
            rec["varianti"].append({"variante": name, "scena": scene, "spec": sp, "risposta": ans})
        records.append(rec)
    return records, rows, pngs


def test_elenco_lettere():
    records, rows, pngs = coppie_lettere(12)
    idonee = [p for p in records if elenco.idonea(p["varianti"][0]["spec"])]
    out, st, ck = Z.elenco_lettere(records, rows, pngs)
    check("elenco lettere: coppie idonee intere", len(out) == 2 * len(idonee) and st["coppie_idonee_verificate"] == len(idonee)
          and len(idonee) >= 2, f"{len(out)} righe, {len(idonee)} idonee su {len(records)}")
    by_pair = {}
    for r in out:
        by_pair.setdefault(r["coppia"], []).append(r)
    check("elenco lettere: due varianti per coppia con gold diversi e stessi PNG",
          all(len(v) == 2 and v[0]["risposta"] != v[1]["risposta"] for v in by_pair.values())
          and all(r["sha256"] == rows[r["scena"][:-len("-elenco")]]["sha256"] and r["membro"] == r["scena"] + ".png"
                  and r["origine"] == "elenco-lettere-1" and r["coppia"].endswith("-elenco") for r in out))
    victim = idonee[0]
    pngs2 = dict(pngs)
    pngs2[victim["varianti"][1]["scena"]] = pngs[idonee[1]["varianti"][1]["scena"]]
    out2, st2, _ = Z.elenco_lettere(records, rows, pngs2)
    check("elenco lettere: una variante alterata scarta l'intera coppia",
          len(out2) == len(out) - 2 and not any(r["coppia"] == f"{victim['coppia']}-elenco" for r in out2),
          st2["coppie_scartate_per_motivo"])


def test_elenco_ampio():
    keys = chiavi_coord(20)
    scenes = [{"scena": k, "famiglia": "coord", "sha256": "x", "dimensioni": [1, 1]} for k in keys]
    scenes.append({"scena": "synth-0000001", "famiglia": "coord", "sha256": "x", "dimensioni": [1, 1]})  # indice non coord
    pngs = {s["scena"]: base.draw(synth.make_spec(s["scena"], "coord", 4))[0] for s in scenes if s["scena"] != "synth-0000001"}
    pngs["synth-0000001"] = b""
    n_ok = sum(elenco.idonea(synth.make_spec(k, "coord", 4)) for k in keys)
    out, st, _ = Z.elenco_ampio(scenes, pngs, quota=3)
    order = sorted(scenes, key=lambda s: Z.fc.sha(f"{Z.SEME_ELENCO}/{s['scena']}".encode()))
    first3 = [s["scena"] for s in order if s["scena"] != "synth-0000001"
              and elenco.idonea(synth.make_spec(s["scena"], "coord", 4))][:3]
    check("elenco ampio: quota e ordine del seme", [r["scena"] for r in out] == [f"{k}-elenco" for k in first3]
          and st["accettate"] == 3 and n_ok >= 3, st)
    out_all, st_all, _ = Z.elenco_ampio(scenes, pngs, quota=100)
    check("elenco ampio: chiave non coord scartata, tutte le idonee accettate",
          st_all["scartate_per_motivo"].get("chiave non di una scena coord") == 1 and len(out_all) == n_ok, st_all)


def test_sviluppo_e_pacchetto():
    records, _, pngs = coppie_lettere(10)
    let_key = [{"scena": v["scena"], "immagine": f"immagini/{v['scena']}.png", "sha256": Z.fc.sha(pngs[v["scena"]])}
               for p in records for v in p["varianti"]]
    let_imgs = {k["immagine"]: pngs[k["scena"]] for k in let_key}
    keys = chiavi_coord(12, True)
    f1_key = [{"scena": k, "compito": "coord/quadrant", "immagine": f"immagini/f{k}.png"} for k in keys]
    f1_imgs = {}
    for k in f1_key:
        f1_imgs[k["immagine"]] = base.draw(synth.make_spec(k["scena"], "coord", 4))[0]
        k["sha256"] = Z.fc.sha(f1_imgs[k["immagine"]])
    excl = {pilota1.instance_digest(synth.make_spec(keys[0], "coord", 4))}
    items, st = Z.sviluppo_elenco(records, let_key, let_imgs, f1_key, f1_imgs, n_ampio=5, train_inst=excl)
    check("sviluppo: istanza di training esclusa, scene v4 fino alla richiesta",
          st["f1_sviluppo"]["accettate"] == 5 and st["f1_sviluppo"]["scartate_per_motivo"].get("istanza presente nel training") == 1
          and not any(it["scena"] == f"{keys[0]}-elenco" for it in items), st)
    with tempfile.TemporaryDirectory() as d:
        out, kd = Path(d) / "out", Path(d) / "chiave"
        info, problems = Z.pacchetto_elenco(items, out, kd)
        vis = Z.leggi(out / "valutazione/elenco-sviluppo/ingressi.jsonl")
        key = Z.leggi(kd / "elenco-sviluppo/chiave.jsonl")
        check("pacchetto: controlli superati, chiave a parte con i campi dell'elenco",
              not problems and len(vis) == len(items) == len(key) and all(set(v) == {"id", "immagine", "domanda"} for v in vis)
              and all(k["compito"] == "coord/elenco" and k["origine"] in ("lettere-sviluppo", "f1-sviluppo") for k in key),
              problems or info)


def test_controlli_mix():
    old = dict(Z.ATTESI), Z.QUOTA_ELENCO
    Z.ATTESI.clear()
    Z.ATTESI.update({"f1-proiettore-1": 2, "lettere-1": 2})
    Z.QUOTA_ELENCO = 1
    try:
        base_rows = [{"scena": f"s{i}", "origine": "f1-proiettore-1", "coppia": None, "compito": f"coord/t{i}",
                      "domanda": "q", "risposta": "r", "sha256": f"h{i}", "membro": f"s{i}.png"} for i in range(2)]
        let = [{"scena": f"l-{v}", "origine": "lettere-1", "coppia": "l", "compito": "coord/pair_lr", "domanda": "q",
                "risposta": "left", "sha256": f"hl{v}", "membro": f"l-{v}.png"} for v in "ab"]
        el = [{"scena": "s0-elenco", "origine": "elenco-ampio-1", "coppia": None, "compito": elenco.COMPITO,
               "domanda": elenco.DOMANDA, "risposta": "A, B", "sha256": "h0", "membro": "s0-elenco.png"}]
        rows = base_rows + let + el
        pngs = {r["scena"]: r["sha256"].encode() for r in rows}
        orig = Z.fc.sha
        Z.fc.sha = lambda b: b.decode()
        c = Z.controlli_mix(rows, pngs)
        ok_ = {k: v for k, v in c.items() if k != "compiti_ampi"}
        bad = rows[:-1] + [dict(el[0], sha256="fuori")]
        c2 = Z.controlli_mix(bad, {**pngs, "s0-elenco": b"fuori"})
        Z.fc.sha = orig
        check("controlli del mix: dati coerenti", all(ok_.values()), c)
        check("controlli del mix: elenco su immagine fuori dal mix segnalato", not c2["elenco_su_immagini_del_mix"])
    finally:
        Z.ATTESI.clear()
        Z.ATTESI.update(old[0])
        Z.QUOTA_ELENCO = old[1]


def passi_finti(r1: float, r2: float, n: int = 150) -> list[dict]:
    return [{"passo": i, "secondi": 1.0 + (0.5 if i < 5 else 0.0), "secondi_ottimizzatore": 0.01,
             "aggiornamento_relativo_tensori": {"projector.fc1.weight": r1, "projector.fc2.weight": r2}} for i in range(n)]


def test_calibrazione():
    r = C.rapporto(passi_finti(0.02, 0.01), passi_finti(0.01, 0.01))
    check("calibrazione: rapporto delle mediane nella finestra (media geometrica)",
          abs(r["media_geometrica_A_su_B"] - 2 ** 0.5) < 1e-12, r["media_geometrica_A_su_B"])
    a = C.regola(0.014, 1.3, None)
    check("regola: fattore in banda → eta1 senza conferma", a["eta"] == 0.018 and not a["serve_conferma"], a)
    b = C.regola(0.014, 4.0, None)
    check("regola: fattore fuori banda senza conferma → nessun eta", b["serve_conferma"] and b["eta"] is None, b)
    c = C.regola(0.014, 4.0, 1.1)
    check("regola: conferma in banda → eta1", c["eta"] == 0.056 and c["come"] == "eta1, confermato", c)
    d = C.regola(0.014, 4.0, 1.5)
    check("regola: conferma fuori banda → seconda correzione", d["eta"] == 0.084, d)
    slow = [dict(s, secondi=1.2) for s in passi_finti(0.01, 0.01, 25)]
    cost = C.costo_blocchi({"adamw": [passi_finti(0.01, 0.01, 25)] * 3, "normuon": [slow] * 3})
    check("costo a blocchi: primi passi esclusi, rapporto delle mediane", abs(cost["rapporto_normuon_su_adamw"] - 1.2) < 1e-12
          and cost["per_ramo"]["adamw"]["passi"] == 3 * (25 - C.ESCLUSI_TEMPI), cost["per_ramo"]["adamw"])


def test_punteggio():
    key = [{"id": "1", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "A, B", "punti": 2},
           {"id": "2", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "B, A", "punti": 2},
           {"id": "3", "coppia": "s3", "origine": "f1-sviluppo", "risposta": "C, D, E", "punti": 3},
           {"id": "4", "coppia": "s4", "origine": "f1-sviluppo", "risposta": "F, G", "punti": 2}]
    preds = [{"id": "1", "testo": "A, B"}, {"id": "2", "testo": "A, B"}, {"id": "3", "testo": "D, C, E"},
             {"id": "4", "testo": "F, G, H"}]
    s = V.punteggio_elenco(key, preds)
    t = s["totale"]
    check("punteggio elenco: sequenze, insiemi, lettere trovate e in più",
          t["sequenza_esatta"] == 1 and t["insieme_esatto"] == 3 and t["lettere_trovate"] == 9 and t["lettere_attese"] == 9
          and t["lettere_in_piu"] == 1 and t["lettere_date"] == 10, t)
    check("punteggio elenco: coppie delle lettere", s["coppie_lettere"] == {"coppie": 1, "sequenze_esatte_entrambe": 0,
                                                                           "insiemi_esatti_entrambi": 1}, s["coppie_lettere"])
    m = lambda d, lo, hi: {"differenza": d, "ic95": [lo, hi]}  # noqa: E731
    cases = [((m(0.06, 0.01, 0.11), m(0, -0.01, 0.01), 1.05, True), "NorMuon"),
             ((m(0.06, 0.01, 0.11), m(0, -0.01, 0.01), 1.20, True), "AdamW: NorMuon non supera il costo"),
             ((m(0.06, 0.01, 0.11), m(-0.03, -0.04, -0.02), 1.0, True), "AdamW: NorMuon non supera la tenuta"),
             ((m(-0.06, -0.1, -0.02), m(0, -0.01, 0.01), 1.0, True), "AdamW: migliore sul primario"),
             ((m(0.02, -0.01, 0.05), m(0, -0.01, 0.01), 1.0, True), "nessun vincitore chiaro: si resta su AdamW"),
             ((m(0.06, 0.01, 0.11), m(0, -0.01, 0.01), 1.0, False), "nessuna decisione: run o valutazioni non conformi")]
    bad = [(want, P.decisione(*a)["esito"]) for a, want in cases if P.decisione(*a)["esito"] != want]
    check("decisione: regola registrata", not bad, bad)


if __name__ == "__main__":
    test_verifica_scena()
    test_elenco_lettere()
    test_elenco_ampio()
    test_sviluppo_e_pacchetto()
    test_controlli_mix()
    test_calibrazione()
    test_punteggio()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
