#!/usr/bin/env python3
"""Test CPU della valutazione comune di un run (limite_vl.valutazione_run attraverso scripts/f1_punteggio.py), su run,
manifest, chiavi e predizioni finte. Ogni run ha nomi qualsiasi, 5 o 6 passi e nessun artefatto dei confronti storici.
- run da ricetta con tre passi di valutazione (2, 4 e il finale 6) ed errori noti al passo finale: valutazione
  completa, primario esatto e componenti, esiti per ID uguali agli errori, scambiate generate distinte dalle ricavate,
  immagini neutre, supplemento con le uscite senza EOS, chiavi verificate, riservato mai aperto;
- run storico senza ricetta né piano (identità dai manifest dei job, cartelle dal loro comando), ripreso dopo un
  tentativo interrotto: stessi risultati per passo; tentativi riportati; mediane dei tempi non disponibili (nessun
  passo oltre i primi 5 di ciascun tentativo) con la causa, senza errori;
- sottoinsieme dei pacchetti: metriche pertinenti, primario non applicabile, aperte solo le chiavi previste;
- risultati parziali, con i passi disponibili consultabili e uscita 3: file previsto assente, passo assente, ID
  duplicato, mancante e inatteso, pacchetto non previsto, chiave con sha256 diverso o assente, run interrotto;
- scambiate ricavate escluse quando la generazione non è a batch 1, primario calcolato lo stesso.
Solo libreria standard e il codice del progetto (nessun torch)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_punteggio as CLI  # noqa: E402
import test_f1_architetture_selezione as TSEL  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402

FAILS: list[str] = []
scrivi = tcp.scrivi
INTERMEDIE = ["f1-sviluppo-campione", "pilota-sviluppo", "lettere-sviluppo", "elenco-sviluppo", "mm-sviluppo",
              "mm-sviluppo-stile-nuovo", "supplemento-32090"]
FINALI = INTERMEDIE + ["f1-addestramento-campione", "f1-sviluppo", "pilota-sviluppo-neutre",
                       "pilota-sviluppo-scambiate"]
NVAL = 2 * len(INTERMEDIE) + len(FINALI)  # file di predizioni del run completo (passi 2, 4 e 6)
APERTI: list[str] = []
_AUDIT = [False]


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ingressi(n: str) -> dict:
    if n.startswith("pilota-sviluppo") and n != "pilota-sviluppo-scambiate":
        return {"valutazione/sviluppo/ingressi.jsonl": "b" * 64}
    return {f"valutazione/{n}/ingressi.jsonl": "a" * 64}


def ambiente(tmp: Path) -> dict:
    """Chiavi complete (test_f1_architetture_selezione), un riservato da non aprire, manifest del corpus e degli
    insiemi con file_chiave e gli ingressi dei pacchetti."""
    ck, pk = TSEL.chiavi_complete(tmp)
    scrivi(pk / "riservato/chiave.jsonl", [{"id": "riservato-0"}])
    corpus, insiemi = tmp / "dati/corpus", tmp / "dati/insiemi"
    corpus.mkdir(parents=True)
    insiemi.mkdir(parents=True)
    (corpus / "manifest.json").write_text(json.dumps({
        "job_id": "90001", "esito": "conforme",
        "file": [{"file": f, "sha256": s} for n in FINALI
                 if not n.startswith("pilota-sviluppo") or n == "pilota-sviluppo-scambiate"
                 for f, s in ingressi(n).items()],
        "file_chiave": [{"file": str(p.relative_to(ck)), "sha256": sha(p)} for p in sorted(ck.rglob("chiave.jsonl"))]}))
    (insiemi / "manifest.json").write_text(json.dumps({
        "job_id": "90002", "esito": "conforme",
        "file": [{"file": "valutazione/sviluppo/ingressi.jsonl", "sha256": "b" * 64}],
        "file_chiave": [{"file": f"{x}/chiave.jsonl", "sha256": sha(pk / f"{x}/chiave.jsonl")}
                        for x in ("riservato", "sviluppo")]}))
    keys = V.carica_chiavi(ck, pk)
    return {"tmp": tmp, "ck": ck, "pk": pk, "corpus": corpus, "insiemi": insiemi, "keys": keys,
            "sha_corpus": sha(corpus / "manifest.json"), "sha_insiemi": sha(insiemi / "manifest.json")}


def errori_finali(keys: dict) -> dict[str, set[str]]:
    cella = {k["id"] for k in keys["mm-sviluppo-stile-nuovo"] if k["compito"] == "pagine/cella"}
    return {"pilota-sviluppo": {k["id"] for k in keys["pilota-sviluppo"] if k["coppia"] == "prova-coords-0000"
                                and k["variante"] == "a"},
            "lettere-sviluppo": {"Llr00b"}, "mm-sviluppo": {"luppo-grafici-valore-c0b"},
            "mm-sviluppo-stile-nuovo": {"nuovo-formule-dettaglio-s0"} | cella,
            "supplemento-32090": {"plotqa000", "unimer000", "unimer001"},
            "f1-addestramento-campione": {"Fsha0", "Fpol0"}}


def predizioni(env: dict, n: str, errori: set[str]) -> list[dict]:
    keys = env["keys"]
    if n == "pilota-sviluppo-scambiate":  # il modello segue l'immagine mostrata
        return [{"id": k["id"], "testo": k["risposta_immagine_mostrata"], "eos": True, "token_generati": 2}
                for k in keys[n]]
    if n == "pilota-sviluppo-neutre":  # nessuna risposta giusta senza figura
        return [{"id": k["id"], "testo": "nessuna", "eos": True, "token_generati": 2} for k in keys[n]]
    rows = TSEL.predizioni_con_errori(keys[n], errori)
    for r in rows:
        if r["id"] == "luppo-grafici-valore-c0b" and r["id"] in errori:
            r["testo"] = "5"  # risponde col gold della variante a
        if n == "supplemento-32090" and r["id"] in ("unimer000", "unimer001"):
            r.update(eos=False, token_generati=32)  # uscite senza EOS al limite dei token
    return rows


def run_finto(env: dict, nome: str, *, ricetta: bool = True, totale: int = 6, valuta=(2, 4), intermedie=INTERMEDIE,
              finali=FINALI, tentativi=((0, 6),), esiti=None, cfg_extra: dict | None = None,
              insiemi: bool = True) -> Path:
    d = env["tmp"] / "runs" / nome
    esiti = esiti or [(91000, tcp.esito(91000, True, True, totale, totale))]
    for _, e in esiti:
        e["durata_s"] = 360.0
    tcp.run_finto(d, totale, esiti, list(tentativi))
    cfg = {"formato": "limite-vl-f1/7", "seme": 0, "max_nuovi_token": 32, "generazione_batch": 1, "contratto": "f",
           "valuta_ai_passi": list(valuta), "valutazioni_intermedie": list(intermedie),
           "valutazioni_finali": list(finali), **(cfg_extra or {})}
    (d / "config.json").write_text(json.dumps(cfg))
    for job, _ in esiti:
        m = {"job_id": str(job), "nodo": "nodo-finto", "gpu": {"nome": "qualsiasi"}, "codice": {"commit": "0" * 40},
             "dati_f1": {"manifest_sha256": env["sha_corpus"]}}
        if insiemi:
            m["insiemi"] = {"manifest_sha256": env["sha_insiemi"]}
        if ricetta:
            m.update(percorsi={"corpus": str(env["corpus"]), "insiemi": str(env["insiemi"]) if insiemi else None},
                     piano={"passi": totale})
        else:
            m.update(comando=["scripts/pilota1_addestramento.py", "addestra", "--dati", str(env["corpus"])]
                     + (["--insiemi", str(env["insiemi"])] if insiemi else []) + ["--out", str(d)],
                     ordine={"passi": totale})
        (d / f"manifest-{job}.json").write_text(json.dumps(m))
    if ricetta:
        (d / "ricetta.json").write_text(json.dumps({
            "nome": nome, "corpus": {"percorso": "${DATA_ROOT}/corpus", "manifest_sha256": env["sha_corpus"]},
            "valutazione": {"insiemi": {"percorso": "${DATA_ROOT}/insiemi", "manifest_sha256": env["sha_insiemi"]}
                            if insiemi else None}}))
        (d / "piano.json").write_text(json.dumps({"passi": totale}))
    val = []
    attesi = {**{q: intermedie for q in valuta if q < totale}, totale: finali}
    err = errori_finali(env["keys"])
    for step, names in sorted(attesi.items()):
        for n in names:
            f = d / f"predizioni/{n}-passo-{step:06d}.jsonl"
            scrivi(f, predizioni(env, n, err.get(n, set()) if step == totale else set()))
            val.append({"passo": step, "pacchetto": n, "file": str(f), "righe": len(env["keys"][n]), "secondi": 2.0,
                        "generazione_batch": 1, "max_nuovi_token": 32, "memoria_picco_byte": 2**29,
                        "file_pacchetto": ingressi(n)})
    scrivi(d / "valutazioni.jsonl", val)
    return d


def valuta(env: dict, run: Path, out: str, chiave: Path | None = None, pilota: bool = True) -> tuple[int, dict, list]:
    """Ingresso operativo (main di scripts/f1_punteggio.py) con le chiavi dell'ambiente: uscita, valutazione.json e
    righe per ID; i file aperti restano in APERTI."""
    args = ["--run", str(run), "--chiave", str(chiave or env["ck"]), "--out", str(env["tmp"] / "out" / out)]
    if pilota:
        args += ["--chiave-pilota", str(env["pk"])]
    APERTI.clear()
    _AUDIT[0] = True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = CLI.main(args)
    finally:
        _AUDIT[0] = False
    o = env["tmp"] / "out" / out
    res = json.loads((o / "valutazione.json").read_text())
    return code, res, V.leggi(o / "per_id.jsonl")


def chiavi_aperte() -> list[str]:
    return sorted({Path(x).parent.name + "/" + Path(x).name for x in APERTI if x.endswith("chiave.jsonl")})


def test_completo(env: dict) -> dict:
    run = run_finto(env, "x-qualsiasi")
    code, res, rows = valuta(env, run, "completo")
    aperte = chiavi_aperte()
    fin = res["passi"]["6"]
    check("run completo: valutazione completa, uscita 0, tutti i controlli superati",
          code == 0 and res["completa"] and res["stato"] == "completa" and all(res["controlli"].values())
          and not res["mancanze"] and not res["non_previsti"], {k: v for k, v in res["controlli"].items() if not v})
    check("run completo: passi previsti 2 e 4 (intermedi) e 6 (finali, totale da piano.json), nessun 3.605",
          res["valutazioni_previste"] == {"2": INTERMEDIE, "4": INTERMEDIE, "6": FINALI}
          and res["addestramento"]["passi_totali"] == 6 and res["addestramento"]["passi_totali_fonti"]["coerenti"]
          and sorted(res["passi"]) == ["2", "4", "6"])
    geo = 1 - (Fraction(1, 150) + Fraction(1, 30)) / 6
    gra, form, pag = (Fraction(20, 21) + 1) / 2, (1 + Fraction(13, 14)) / 2, (1 + Fraction(1, 2)) / 2
    esatti = {k: Fraction(v) for k, v in fin["primario"]["punteggi_esatti"].items()}
    check("primario esatto al passo finale dalle predizioni (frazioni), 1 ai passi senza errori; supplemento fuori",
          esatti["primario"] == (geo + gra + form + pag) / 4 and esatti["plotqa"] == Fraction(63, 64)
          and esatti["unimer"] == Fraction(58, 60)
          and fin["primario"]["punteggi"]["primario"] == float(esatti["primario"])
          and res["passi"]["2"]["primario"]["punteggi_esatti"]["primario"] == "1/1",
          {k: str(v) for k, v in esatti.items()})
    check("componenti del primario: coordinate 149/150 su 150 coppie, lettere pair_lr 29/30",
          fin["primario"]["componenti"]["geometria|pilota-sviluppo|coords"]
          == {"corrette": 149, "n": 150, "grappoli": 150}
          and fin["primario"]["componenti"]["geometria|lettere-sviluppo|coord/pair_lr"]["corrette"] == 29)
    err = errori_finali(env["keys"])
    per = {}
    for r in rows:
        if r["passo"] == 6:
            per.setdefault(r["pacchetto"], {})[r["id"]] = r
    check("esiti per ID al passo finale: sbagliati esattamente gli errori scelti, una riga per ID della chiave",
          all({i for i, r in per[p].items() if not r["esito"]} == err[p] for p in err)
          and all(sorted(per[p]) == sorted(k["id"] for k in env["keys"][p]) for p in err)
          and len(rows) == res["righe_per_id"], {p: len(per.get(p, {})) for p in err})
    sw, ric = per["pilota-sviluppo-scambiate"], per[V.RICAVATE]
    altra = {k["id"]: o["id"] for k in env["keys"]["pilota-sviluppo"] for o in env["keys"]["pilota-sviluppo"]
             if o["coppia"] == k["coppia"] and o["variante"] != k["variante"]}
    check("scambiate generate e ricavate distinte: col gold originale sempre sbagliate; con quello mostrato giuste, "
          "salvo le ricavate dalla variante sbagliata; neutre tutte sbagliate",
          all(r["esito"] == 0 and r["esito_immagine_mostrata"] == 1 for r in sw.values())
          and sorted(ric) == sorted(sw) and all(r["esito"] == 0 for r in ric.values())
          and ({i for i, r in ric.items() if not r["esito_immagine_mostrata"]}
               == {altra[i] for i in err["pilota-sviluppo"]})
          and all(r["esito"] == 0 for r in per["pilota-sviluppo-neutre"].values()))
    vis = fin["informazione_visiva"]
    q = vis["pilota-sviluppo"]["quadrant"]
    check("informazione visiva: pilota con scambiata ricavata, generata e neutra; condizioni registrate",
          vis["condizioni_scambiate_ricavate"]["ricavabili"] and q["immagine_scambiata"]["quota_originale"] == 0
          and q["immagine_scambiata_generata"]["quota_immagine_mostrata"] == 1
          and q["immagine_neutra"]["coppie_corrette"] == 0
          and vis["mm-sviluppo"]["grafici|grafici/valore"]["corretta_meno_scambiata"] == 0.5, q)
    sup = fin["supplemento"]
    check("supplemento e uscite: UniMER 58/60 con 2 uscite senza EOS al limite di 32 token, anche per pacchetto",
          sup["unimer"]["corrette"] == 58 and sup["unimer"]["senza_eos_al_limite_di_32_token"] == 2
          and (fin["uscite"]["per_pacchetto"]["supplemento-32090"]
               == {"righe": 124, "senza_eos": 2, "senza_eos_al_limite": 2}))
    check("chiavi: tutte verificate col file_chiave dei manifest, aperte una volta; riservato mai aperto",
          all(v["ok"] for v in res["chiavi"].values()) and "riservato/chiave.jsonl" not in aperte
          and "sviluppo/chiave.jsonl" in aperte
          and res["identita"]["dati"]["corpus"]["cartella_da"] == "manifest dei job",
          aperte)
    c = res["costi"]
    check("costi: un tentativo, 1 passo oltre i primi 5, ore dei job e delle valutazioni dai registri",
          (c["passi"], c["tentativi"], c["secondi_mediana"], c["ore_gpu"], c["valutazioni_registrate"])
          == (1, 1, 1.0, 0.1, NVAL) and c["ore_valutazioni"] == round(NVAL * 2.0 / 3600, 3)
          and not c["non_disponibili"], c)
    return res


def test_storico_ripreso(env: dict, rif: dict):
    esiti = [(91010, tcp.esito(91010, False, False, 3, 6)), (91011, tcp.esito(91011, True, True, 6, 6))]
    run = run_finto(env, "storico", ricetta=False, tentativi=((0, None), (3, 6)), esiti=esiti)
    code, res, _ = valuta(env, run, "storico")
    check("run storico ripreso: completa, identità dai manifest dei job, tentativo scelto quello completo",
          code == 0 and res["completa"] and not res["identita"]["ricetta"]
          and res["identita"]["dati"]["corpus"]["sha256_atteso"] == env["sha_corpus"]
          and res["addestramento"]["tentativo_scelto"]["job"] == 91011
          and res["addestramento"]["tentativi"]["tentativi_senza_fine"] == 1,
          {k: v for k, v in res["controlli"].items() if not v})
    senza_file = lambda r: {k: {c: v for c, v in p.items() if c != "file"} for k, p in r["passi"].items()}  # noqa: E731
    check("run storico ripreso: stessi risultati per passo del run da ricetta (salvo i percorsi dei file)",
          senza_file(res) == senza_file(rif))
    c = res["costi"]
    check("costi di un run breve: nessun passo oltre i primi 5 di ciascun tentativo → mediane None con la causa",
          c["passi"] == 0 and c["secondi_mediana"] is None and c["secondi_ottimizzatore_mediana"] is None
          and "secondi_mediana" in c["non_disponibili"] and (c["tentativi"], c["tentativi_in_passi"]) == (2, 2), c)


def test_sottoinsieme(env: dict):
    run = run_finto(env, "solo-mm", totale=5, valuta=(3,), intermedie=["mm-sviluppo", "f1-sviluppo-campione"],
                    finali=["mm-sviluppo", "supplemento-32090"], insiemi=False, tentativi=((0, 5),),
                    esiti=[(91020, tcp.esito(91020, True, True, 5, 5))])
    code, res, rows = valuta(env, run, "solo-mm", pilota=False)
    aperte = chiavi_aperte()
    check("sottoinsieme: completa senza chiave del pilota, primario non applicabile, metriche dei pacchetti previsti",
          code == 0 and res["completa"] and all(not p["primario"]["applicabile"] for p in res["passi"].values())
          and sorted(res["passi"]["5"]["pacchetti"]) == ["mm-sviluppo", "supplemento-32090"]
          and "supplemento" in res["passi"]["5"] and not res["identita"]["dati"]["insiemi"]["necessari"],
          {k: v for k, v in res["controlli"].items() if not v})
    check("sottoinsieme: aperte solo le chiavi dei pacchetti previsti",
          aperte == ["f1-sviluppo-campione/chiave.jsonl", "mm-sviluppo/chiave.jsonl", "supplemento-32090/chiave.jsonl"]
          and {r["pacchetto"] for r in rows} == {"mm-sviluppo", "f1-sviluppo-campione", "supplemento-32090"}, aperte)


def copia(env: dict, nome: str) -> Path:
    d = env["tmp"] / "runs" / nome
    shutil.copytree(env["tmp"] / "runs" / "x-qualsiasi", d)
    return d


def test_parziali(env: dict):
    casi = {}
    d = copia(env, "manca-file")
    (d / "predizioni/f1-sviluppo-passo-000006.jsonl").unlink()
    casi["file previsto assente"] = (d, lambda r: {"passo": 6, "pacchetto": "f1-sviluppo",
                                                   "motivo": "file di predizioni assente"} in r["mancanze"])
    d = copia(env, "manca-passo")
    for f in (d / "predizioni").glob("*-passo-000004.jsonl"):
        f.unlink()
    casi["passo assente"] = (d, lambda r: r["mancanze"][0]["motivo"] == "passo di valutazione assente"
                             and r["mancanze"][0]["passo"] == 4 and sorted(r["passi"]) == ["2", "6"])
    d = copia(env, "id-incompleti")  # al passo 2: un ID duplicato, uno mancante e uno inatteso in tre pacchetti
    for n, f in (("lettere-sviluppo", lambda rs: rs + rs[:1]), ("mm-sviluppo", lambda rs: rs[1:]),
                 ("supplemento-32090", lambda rs: rs + [{**rs[0], "id": "ID-INATTESO"}])):
        scrivi(d / f"predizioni/{n}-passo-000002.jsonl", f(V.leggi(d / f"predizioni/{n}-passo-000002.jsonl")))
    casi["ID duplicato, mancante e inatteso"] = (
        d, lambda r: sorted((m["pacchetto"], m["duplicati"], m["mancanti"], m["inattesi"]) for m in r["mancanze"])
        == [("lettere-sviluppo", 1, 0, 0), ("mm-sviluppo", 0, 1, 0), ("supplemento-32090", 0, 0, 1)]
        and all(m["passo"] == 2 and m["motivo"] == "ID incompleti" for m in r["mancanze"])
        and r["passi"]["2"]["primario"]["disponibile"] is False and r["passi"]["4"]["primario"]["disponibile"])
    d = copia(env, "estraneo")
    shutil.copy(d / "predizioni/f1-sviluppo-passo-000006.jsonl", d / "predizioni/f1-sviluppo-passo-000002.jsonl")
    shutil.copy(d / "predizioni/mm-sviluppo-passo-000004.jsonl", d / "predizioni/mm-sviluppo-passo-000003.jsonl")
    casi["pacchetto e passo non previsti"] = (d, lambda r: [(x["passo"], x["pacchetto"]) for x in r["non_previsti"]]
                                             == [(2, "f1-sviluppo"), (3, "mm-sviluppo")] and not r["mancanze"]
                                             and "f1-sviluppo" not in r["passi"]["2"]["pacchetti"])
    d = copia(env, "interrotto")
    for f in list(d.glob("esito-*.json")):
        f.unlink()
    (d / "esito-91000.json").write_text(json.dumps(tcp.esito(91000, False, False, 4, 6)))
    for f in (d / "predizioni").glob("*-passo-000006.jsonl"):
        f.unlink()
    casi["run interrotto"] = (d, lambda r: not r["controlli"]["addestramento_completato"]
                              and r["mancanze"][-1]["passo"] == 6 and r["passi"]["4"]["primario"]["disponibile"])
    for nome, (d, ok) in casi.items():
        code, res, _ = valuta(env, d, nome.replace(" ", "-"))
        check(f"parziale ({nome}): uscita 3, stato parziale, causa riportata, passi disponibili consultabili",
              code == 3 and res["stato"] == "parziale" and not res["completa"] and ok(res) and res["passi"],
              res["mancanze"][:2] or res["non_previsti"] or {k: v for k, v in res["controlli"].items() if not v})
    ck2 = env["tmp"] / "chiave-alterata"
    shutil.copytree(env["ck"], ck2)
    with open(ck2 / "mm-sviluppo/chiave.jsonl", "a") as fh:
        fh.write("\n")
    (ck2 / "elenco-sviluppo/chiave.jsonl").unlink()
    code, res, _ = valuta(env, env["tmp"] / "runs" / "x-qualsiasi", "chiave-alterata", chiave=ck2)
    check("chiave con sha256 diverso o assente: non decodificata, pacchetto senza punteggio, primario non disponibile",
          code == 3 and not res["controlli"]["chiavi_verificate"]
          and res["chiavi"]["mm-sviluppo"]["problema"] == "sha256 diverso dal manifest"
          and res["chiavi"]["elenco-sviluppo"]["problema"] == "file assente"
          and {"passo": 2, "pacchetto": "mm-sviluppo", "motivo": "chiave non disponibile"} in res["mancanze"]
          and res["passi"]["6"]["primario"]["motivo"] == "chiavi del primario non verificate",
          {n: v.get("problema") for n, v in res["chiavi"].items() if not v["ok"]})


def test_batch(env: dict):
    d = copia(env, "batch-2")
    cfg = json.loads((d / "config.json").read_text())
    (d / "config.json").write_text(json.dumps({**cfg, "generazione_batch": 2}))
    code, res, rows = valuta(env, d, "batch-2")
    fin = res["passi"]["6"]
    vis = fin["informazione_visiva"]
    check("generazione a batch 2: scambiate ricavate escluse (pilota, lettere, multimodali), primario calcolato",
          code == 0 and not vis["condizioni_scambiate_ricavate"]["ricavabili"]
          and all(v["immagine_scambiata"] is None for v in vis["pilota-sviluppo"].values())
          and vis["lettere-sviluppo"]["coord/pair_lr"]["corretta_meno_scambiata"] is None
          and V.RICAVATE not in fin["pacchetti"] and fin["primario"]["disponibile"]
          and not any(r["pacchetto"] == V.RICAVATE for r in rows), vis["condizioni_scambiate_ricavate"])


def main() -> int:
    sys.addaudithook(lambda ev, a: APERTI.append(str(a[0])) if _AUDIT[0] and ev == "open" else None)
    os.environ.setdefault("SLURM_JOB_ID", "test")
    with tempfile.TemporaryDirectory() as td:
        env = ambiente(Path(td))
        rif = test_completo(env)
        test_storico_ripreso(env, rif)
        test_sottoinsieme(env)
        test_parziali(env)
        test_batch(env)
    print(f"\n{len(FAILS)} falliti" if FAILS else "\ntutti i controlli superati")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
