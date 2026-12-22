"""Valutazione comune di un run del trainer (scripts/f1_punteggio.py, slurm/evaluate.sbatch): dalla cartella del run ai
risultati per passo e per ID, senza dipendere dall'architettura né dall'esperimento che ha prodotto le predizioni. Le
chiavi si aprono solo qui, dopo il training: il trainer non le legge. I punteggi di un passo sono quelli comuni di
limite_vl.f1_valutazione; i file del run non si modificano.

- **Registri** (`registri`): ogni file del run si legge una volta, con lo sha256 dei byte letti: config.json,
  ricetta.json, piano.json, esito-<job>.json, manifest-<job>.json, tentativi.jsonl, passi.jsonl e valutazioni.jsonl,
  quando ci sono. piano.tsv e consumati.tsv non servono alla valutazione e non si leggono.
- **Run completato** (`esito_completato`): fra gli esito-<job>.json, in ordine di job, l'ultimo conforme con
  l'addestramento completo fino a passi_totali, coerente con tentativi.jsonl (evento di fine al passo finale) e con
  passi.jsonl (passi 0..totale-1 una volta, in ordine); gli altri tentativi si riportano.
- **Passi e pacchetti previsti** (`passi_totali`, `pacchetti_attesi`): il totale dei passi viene da piano.json, poi dai
  manifest dei job (piano o ordine), poi dagli esiti; le fonti presenti devono coincidere. I pacchetti seguono la regola
  del valutatore del trainer: gli intermedi ai passi di valuta_ai_passi prima della fine, i finali al passo finale.
  Le liste vuote non richiedono predizioni. `protocollo` confronta la config con ricetta, manifest e generazioni.
- **Identità dei dati** (`sorgenti`): sha256 dei manifest del corpus e degli insiemi del pilota dalla ricetta (o, per i
  run precedenti alla ricetta, dai manifest dei job), uguali a quelli registrati da ogni tentativo; cartelle dalle
  opzioni, altrimenti dai percorsi registrati nei manifest dei job, altrimenti dalla ricetta risolta con l'ambiente.
  Ogni manifest si legge una volta e si interpreta dagli stessi byte di cui si verifica lo sha256
  (f1_dati.leggi_manifest). Gli ingressi registrati in valutazioni.jsonl (`file_pacchetto`) devono avere gli sha256 del
  campo `file` dei manifest per il JSONL e il TAR della condizione prevista. Il riuso non documenta la generazione.
- **Chiavi** (`chiavi_verificate`): solo quelle dei pacchetti previsti, più la chiave delle immagini scambiate se si
  possono ricavare dallo sviluppo del pilota e quella dello sviluppo del pilota per le neutre. Ognuna si legge
  una volta: sha256 dei byte uguale a quello del campo `file_chiave` del manifest originale (corpus o insiemi), righe
  dagli stessi byte. Del pilota si apre solo `sviluppo/chiave.jsonl`: il riservato resta chiuso.
- **Passi** (`valuta`): i passi previsti si valutano uno alla volta (f1_valutazione.valuta_passo con i soli file
  previsti); del passo restano la sintesi e le righe per ID, scritte subito, e le predizioni si liberano. Un file di un
  pacchetto o di un passo non previsto non si punteggia e rende la valutazione non completa. Le scambiate ricavate (dal
  pilota, dalle lettere e dai multimodali) valgono solo con generazione greedy (quella del trainer) a batch 1, dalla
  config e da valutazioni.jsonl.
- **Primario** (`primario`): applicabile solo se il passo prevede tutti i suoi pacchetti; altrimenti non si calcola, e
  non si ripesano le famiglie. Se applicabile ma incompleto è non disponibile, col motivo.
- **Costi** (`costo`, `costi`): convenzioni storiche (mediane senza i primi ESCLUSI_TEMPI passi di ciascun tentativo,
  picco di memoria, ore dagli esiti e dalle valutazioni); un valore senza osservazioni è None, con la causa in
  `non_disponibili`, mai zero.
- **Esito** (`valuta`): la valutazione è completa solo se il run è completato, i dati e le chiavi sono quelli
  registrati, i passi e i pacchetti previsti ci sono tutti e completi, ogni file è registrato in valutazioni.jsonl e non
  ci sono file non previsti o discordanze. Senza valutazioni previste o a controlli falliti è parziale.
  `generazione` riporta la config, `uscite` e supplemento usano il limite registrato per ciascun pacchetto.

Solo libreria standard.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from . import f1_dati
from . import f1_selezione as S
from . import f1_valutazione as V
from . import ricetta as ricette

FORMATO = "limite-vl-valutazione-run/1"
ESCLUSI_TEMPI = 5  # passi iniziali di ogni tentativo fuori dalle mediane dei tempi (convenzione storica)
PRIMARIO = V.COMPONENTI  # pacchetti del primario e del supplemento, tutti previsti nel passo perché si applichi
SCAMBIATE = "pilota-sviluppo-scambiate"
# campi descrittivi della chiave copiati nelle righe per ID
CAMPI_CHIAVE = ("compito", "coppia", "variante", "famiglia", "stile", "sorgente", "origine")
_JOB = re.compile(r"(?:esito|manifest)-(\d+)\.json")


def _job(path: Path) -> int:
    m = _JOB.fullmatch(Path(path).name)
    return int(m.group(1)) if m else -1


def _leggi(path: Path, jsonl: bool):
    raw = Path(path).read_bytes()
    return (V.righe_jsonl(raw) if jsonl else json.loads(raw.decode("utf-8"))), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- registri del run

def registri(run: Path) -> dict:
    """I registri del run, ciascuno letto una volta: contenuto (None se il file manca) e sha256 dei byte in `file`."""
    run = Path(run)
    reg: dict = {"run": run, "file": {}, "esiti": [], "manifest": {}}
    for nome, campo, jsonl in (("config.json", "config", False), ("ricetta.json", "ricetta", False),
                               ("piano.json", "piano", False), ("tentativi.jsonl", "eventi", True),
                               ("passi.jsonl", "passi", True), ("valutazioni.jsonl", "valutazioni", True)):
        reg[campo] = None
        if (run / nome).is_file():
            reg[campo], reg["file"][nome] = _leggi(run / nome, jsonl)
    for p in sorted(run.glob("esito-*.json"), key=_job):
        e, reg["file"][p.name] = _leggi(p, False)
        reg["esiti"].append((p.name, _job(p), e))
    for p in sorted(run.glob("manifest-*.json"), key=_job):
        if _job(p) >= 0:
            reg["manifest"][_job(p)], reg["file"][p.name] = _leggi(p, False)
    return reg


def esito_completato(run: Path, reg: dict | None = None) -> dict:
    """Esito del tentativo che ha completato il run, coi controlli di coerenza; tutti i tentativi riportati. `reg`: i
    registri già letti (`registri`)."""
    reg = registri(run) if reg is None else reg
    tutti = []
    for nome, job, e in reg["esiti"]:
        a = e.get("addestramento") or {}
        tutti.append({"file": nome, "job": job, "esito": e.get("esito"), "completo": a.get("completo"),
                      "ok": a.get("ok"), "passo_iniziale": a.get("passo_iniziale"),
                      "passo_finale": a.get("passo_finale"), "passi_totali": a.get("passi_totali"),
                      "errore": e.get("errore")})
    buoni = [t for t in tutti if t["esito"] == "conforme" and t["completo"] is True and t["ok"] is True
             and t["passo_finale"] == t["passi_totali"]]
    scelto = buoni[-1] if buoni else None
    eventi = reg["eventi"] or []
    inizi = [e for e in eventi if e["evento"] == "inizio"]
    fini = [e for e in eventi if e["evento"] == "fine"]
    passi = reg["passi"] or []
    tot = scelto["passi_totali"] if scelto else None
    controlli = {"esito_conforme_e_completo": scelto is not None,
                 "fine_al_passo_finale": bool(scelto) and any(e["passo_finale"] == tot for e in fini),
                 "passi_una_volta_in_ordine": bool(scelto) and [r["passo"] for r in passi] == list(range(tot))}
    return {"tentativi_con_esito": tutti, "tentativi_registrati": len(inizi),
            "tentativi_senza_fine": len(inizi) - len(fini), "scelto": scelto, "controlli": controlli,
            "valido": all(controlli.values())}


def passi_totali(reg: dict) -> tuple[int | None, dict]:
    """Passi del run da piano.json, altrimenti dai manifest dei job (piano della ricetta o ordine dei dati), altrimenti
    dagli esiti; con le fonti trovate e se coincidono."""
    fonti = {}
    if reg["piano"] is not None:
        fonti["piano.json"] = [reg["piano"].get("passi")]
    man = [(m.get("piano") or m.get("ordine") or {}).get("passi") for m in reg["manifest"].values()]
    if any(x is not None for x in man):
        fonti["manifest"] = sorted({x for x in man if x is not None})
    es = [(e.get("addestramento") or {}).get("passi_totali") for _, _, e in reg["esiti"]]
    if any(x is not None for x in es):
        fonti["esiti"] = sorted({x for x in es if x is not None})
    valori = {x for v in fonti.values() for x in v}
    tot = next((v[0] for v in fonti.values() if len(v) == 1), None)
    return tot, {"fonti": fonti, "coerenti": len(valori) == 1}


def pacchetti_attesi(cfg: dict, passi_totali: int | None) -> dict[int, list[str]]:
    """Pacchetti che il valutatore del trainer genera per passo: gli intermedi ai passi di valuta_ai_passi prima della
    fine, i finali al passo finale (passi_totali, anche se compare in valuta_ai_passi). Senza totale, i soli
    intermedi."""
    out = {int(q): list(cfg.get("valutazioni_intermedie", [])) for q in cfg.get("valuta_ai_passi", [])
           if not passi_totali or int(q) < int(passi_totali)}
    if passi_totali:
        out[int(passi_totali)] = list(cfg.get("valutazioni_finali", []))
    return {step: nomi for step, nomi in out.items() if nomi}


def protocollo(reg: dict, attesi: dict) -> tuple[dict, list[dict]]:
    """Generazioni per passo e pacchetto e discordanze con config.json. Un riuso non sostituisce la generazione
    precedente. I manifest storici hanno la config piatta, quelli nuovi anche la ricetta e la precisione effettiva."""
    cfg = reg["config"]
    generazioni = defaultdict(dict)
    problemi = []
    parametri = ("generazione_batch", "max_nuovi_token")
    campi = (*parametri, "valuta_ai_passi", "valutazioni_intermedie", "valutazioni_finali",
             "contratto", "risoluzione", "vision_precision")

    def confronta(fonte, dati, nomi, riferimento=cfg, **posizione):
        for k in nomi:
            if ricette.differenze(riferimento.get(k), dati.get(k)):
                problemi.append({"fonte": fonte, **posizione, "campo": k,
                                 "atteso": riferimento.get(k), "registrato": dati.get(k)})

    def ricetta(fonte, ric):
        if ric is not None:
            v = ric["valutazione"]
            confronta(fonte, {**ric.get("addestramento", {}), **ric.get("modello", {}), **v,
                               "valutazioni_intermedie": v.get("intermedie"), "valutazioni_finali": v.get("finali")}, campi)

    ricetta("ricetta.json", reg["ricetta"])
    # La precisione dei prodotti in valutazione può differire da quella del training.
    precisione = {"generazione_batch": cfg.get("generazione_batch")}
    precisione["prodotti_proiettori"] = "fp32"  # anche se il training usa bf16
    vision = cfg.get("vision_precision")
    if vision in ("fp32", "tf32", "bf16"):
        precisione["encoder_pesi"] = ["torch.bfloat16" if vision == "bf16" else "torch.float32"]
    for job, m in reg["manifest"].items():
        fonte = f"manifest-{job}.json"
        if m.get("config") is not None:
            confronta(fonte + ".config", m["config"], campi)
        ricetta(fonte + ".ricetta", (m.get("ricetta") or {}).get("contenuto"))
        p = (m.get("precisione") or {}).get("valutazione") or {}
        confronta(fonte + ".precisione.valutazione", p, sorted(precisione.keys() & p.keys()), precisione)

    for r in reg["valutazioni"] or []:
        step, nome = r["passo"], r["pacchetto"]
        pos = {"passo": step, "pacchetto": nome}
        if nome not in attesi.get(step, []):
            problemi.append({"fonte": "valutazioni.jsonl", **pos, "motivo": "valutazione non prevista"})
        if "file" in r and Path(r["file"]).name != f"{nome}-passo-{step:06d}.jsonl":
            problemi.append({"fonte": "valutazioni.jsonl", **pos, "motivo": "nome del file di predizioni diverso"})
        if r.get("gia_presenti"):
            continue
        confronta("valutazioni.jsonl", r, parametri, **pos)
        if "greedy" in r:
            confronta("valutazioni.jsonl", r, ("greedy",), {"greedy": True}, **pos)
        if ("encoder_pesi" in r or "prodotti_proiettori" in r) and "encoder_pesi" in precisione:
            confronta("valutazioni.jsonl", r, ("encoder_pesi",), precisione, **pos)
        if "prodotti_proiettori" in r:  # la sonda registra i contatori dei forward per modo
            modi = list(r["prodotti_proiettori"])
            effettiva = {"prodotti_proiettori": modi[0] if len(modi) == 1 else modi}
            confronta("valutazioni.jsonl", effettiva, ("prodotti_proiettori",), precisione, **pos)
        generazioni[step][nome] = r
    # L'esito del singolo tentativo può mancare dopo un'interruzione. Quando c'è, riscontrare le sue generazioni.
    for fonte, _, e in reg["esiti"]:
        for r in e.get("valutazioni", []):
            if not r.get("gia_presenti"):
                step, nome = r["passo"], r["pacchetto"]
                confronta(fonte, r, (*parametri, "file_pacchetto"), generazioni[step].get(nome, {}),
                          passo=step, pacchetto=nome)
    return generazioni, problemi


def mancanze(attesi: dict[int, list[str]], valutati: dict[int, dict]) -> list[dict]:
    """Passi e pacchetti previsti assenti o incompleti: passo senza alcun file, file assente, chiave non disponibile, ID
    incompleti (duplicati, mancanti o inattesi), scambiate ricavate incomplete. `valutati`: {passo: {"completezza"}}."""
    out = []
    for step, names in sorted(attesi.items()):
        if step not in valutati:
            out.append({"passo": step, "motivo": "passo di valutazione assente", "pacchetti": list(names)})
            continue
        comp = valutati[step].get("completezza", {})
        for n in names:
            c = comp.get(n)
            if c is None:
                out.append({"passo": step, "pacchetto": n, "motivo": "file di predizioni assente"})
            elif c.get("senza_chiave"):
                out.append({"passo": step, "pacchetto": n, "motivo": "chiave non disponibile"})
            elif c.get("campi_non_ammessi"):
                out.append({"passo": step, "pacchetto": n, "motivo": "predizioni non valide",
                            "campi_non_ammessi": c["campi_non_ammessi"]})
            elif not c.get("completa"):
                out.append({"passo": step, "pacchetto": n, "motivo": "ID incompleti", **{k: c.get(k) for k in (
                    "righe", "id_attesi", "duplicati", "mancanti", "inattesi")}})
        ric = comp.get(V.RICAVATE, {})
        if ("pilota-sviluppo" in names and comp.get("pilota-sviluppo", {}).get("completa")
                and not ric.get("completa") and "non_ricavabili" not in ric):
            out.append({"passo": step, "pacchetto": V.RICAVATE,
                        "motivo": "chiave non disponibile" if ric.get("senza_chiave") else "non complete"})
    return out


# ---------------------------------------------------------------- costi

def costo(run: Path, reg: dict | None = None) -> dict:
    """Convenzione storica: passi di passi.jsonl senza i primi ESCLUSI_TEMPI eseguiti in ciascun tentativo (campo
    tentativo), mediane dei secondi e dei secondi dell'ottimizzatore, picco di memoria; tentativi = valori distinti del
    campo. Una statistica senza osservazioni è None, con la causa in `non_disponibili`."""
    reg = registri(run) if reg is None else reg
    per_tentativo: dict[int, list[dict]] = defaultdict(list)
    for r in reg["passi"] or []:
        per_tentativo[r["tentativo"]].append(r)
    steps = [r for rs in per_tentativo.values() for r in sorted(rs, key=lambda r: r["passo"])[ESCLUSI_TEMPI:]]
    mem = [r["memoria_picco_byte"] for rs in per_tentativo.values() for r in rs if "memoria_picco_byte" in r]
    nd: dict[str, str] = {}

    def mediana(campo: str):
        if not steps:
            nd[f"{campo}_mediana"] = ("passi.jsonl assente" if reg["passi"] is None else
                                      f"nessun passo oltre i primi {ESCLUSI_TEMPI} di ciascun tentativo")
            return None
        if not all(campo in r for r in steps):
            nd[f"{campo}_mediana"] = f"{campo} non registrato in tutti i passi"
            return None
        return statistics.median(r[campo] for r in steps)

    out = {"passi": len(steps), "tentativi": len(per_tentativo), "secondi_mediana": mediana("secondi"),
           "secondi_ottimizzatore_mediana": mediana("secondi_ottimizzatore"),
           "memoria_picco_gib": round(max(mem) / 2**30, 2) if mem else None}
    if not mem:
        nd["memoria_picco_gib"] = "memoria_picco_byte non registrata"
    return {**out, "non_disponibili": nd}


def costi(run: Path, reg: dict | None = None) -> dict:
    """`costo` più le convenzioni dei confronti storici (f1_architetture_3, punteggio 32224): tentativi = esiti
    registrati, ore_gpu = durate dei job con esito, ore_valutazioni = secondi registrati in valutazioni.jsonl, picco di
    memoria delle valutazioni; e i conteggi che le qualificano. Un esito senza durata o una valutazione senza secondi
    (file già presente) non conta come zero: si contano a parte, e senza alcun valore la statistica è None."""
    reg = registri(run) if reg is None else reg
    c = costo(run, reg)
    nd = c.pop("non_disponibili")
    esiti = [e for _, _, e in reg["esiti"]]
    durate = [e["durata_s"] for e in esiti if isinstance(e.get("durata_s"), (int, float))]
    val = reg["valutazioni"] or []
    sec = [r["secondi"] for r in val if isinstance(r.get("secondi"), (int, float))]
    mem = [r["memoria_picco_byte"] for r in val if "memoria_picco_byte" in r]
    passi = reg["passi"] or []
    sec_passi = [r["secondi"] for r in passi if isinstance(r.get("secondi"), (int, float))]
    out = {**c, "tentativi_in_passi": c["tentativi"], "tentativi": len(esiti),
           "tentativi_registrati": sum(e.get("evento") == "inizio" for e in reg["eventi"] or []),
           "passi_registrati": len(passi),
           "ore_passi": round(sum(sec_passi) / 3600, 3) if sec_passi else None,
           "ore_gpu": round(sum(durate) / 3600, 3) if durate else None, "esiti_senza_durata": len(esiti) - len(durate),
           "ore_valutazioni": round(sum(sec) / 3600, 3) if sec else None,
           "valutazioni_registrate": len(val), "valutazioni_senza_secondi": len(val) - len(sec),
           "memoria_picco_valutazioni_gib": round(max(mem) / 2**30, 2) if mem else None}
    for campo, motivo in (("ore_passi", "nessun passo con secondi in passi.jsonl"),
                          ("ore_gpu", "nessun esito con durata_s"),
                          ("ore_valutazioni", "nessuna valutazione con secondi in valutazioni.jsonl"),
                          ("memoria_picco_valutazioni_gib", "memoria_picco_byte non registrata nelle valutazioni")):
        if out[campo] is None:
            nd[campo] = motivo
    return {**out, "non_disponibili": nd}


# ---------------------------------------------------------------- identità dei dati e chiavi

def _cartelle_registrate(reg: dict, campo: str, opzione: str) -> list[str]:
    out = set()
    for m in reg["manifest"].values():
        p = (m.get("percorsi") or {}).get(campo)
        cmd = m.get("comando") or []
        if p is None and opzione in cmd[:-1]:
            p = cmd[cmd.index(opzione) + 1]
        if p:
            out.add(p)
    return sorted(out)


def sorgenti(reg: dict, cartelle: dict[str, Path | None], servono_insiemi: bool, env) -> dict:
    """Corpus e insiemi del run: sha256 registrati, cartella e manifest letto ((contenuto, sha256) o None), coi
    problemi. `cartelle`: {"corpus", "insiemi"} dalle opzioni (None: registrate)."""
    ric = reg["ricetta"]
    out = {}
    for fonte, campo_man, opzione in (("corpus", "dati_f1", "--dati"), ("insiemi", "insiemi", "--insiemi")):
        d: dict = {"problemi": []}
        out[fonte] = d
        registrati = sorted({(m.get(campo_man) or {}).get("manifest_sha256")
                             for m in reg["manifest"].values()} - {None})
        if ric is not None:
            atteso = (ric["corpus"]["manifest_sha256"] if fonte == "corpus"
                      else ((ric["valutazione"].get("insiemi") or {}).get("manifest_sha256")))
            d["sha256_ricetta"] = atteso
        else:
            atteso = registrati[0] if len(registrati) == 1 else None
        d["sha256_registrati_dai_job"] = registrati
        d["sha256_atteso"] = atteso
        if fonte == "insiemi" and not servono_insiemi:
            d["necessari"] = False
            continue
        d["necessari"] = True
        if atteso is None:
            d["problemi"].append("sha256 del manifest non registrato" if not registrati
                                 else f"sha256 registrati diversi fra i job: {registrati}")
        elif registrati and registrati != [atteso]:
            d["problemi"].append(f"sha256 registrati dai job {registrati} diversi da {atteso}")
        rec = _cartelle_registrate(reg, fonte, opzione)
        if cartelle.get(fonte) is not None:
            cartella, d["cartella_da"] = Path(cartelle[fonte]), "opzione"
        elif len(rec) == 1:
            cartella, d["cartella_da"] = Path(rec[0]), "manifest dei job"
        elif not rec and ric is not None:
            try:
                cartella, d["cartella_da"] = ricette.percorsi(ric, env)[fonte], "ricetta"
            except (KeyError, ValueError) as e:
                cartella = None
                d["problemi"].append(f"cartella della ricetta non risolta: {e}")
        else:
            cartella = None
            d["problemi"].append("cartella non registrata" if not rec else f"cartelle registrate diverse: {rec}")
        if cartella is None and not d["problemi"]:
            d["problemi"].append("cartella non disponibile")
        d["cartella"] = None if cartella is None else str(cartella)
        d["_manifest"] = None
        if cartella is not None and atteso is not None:
            try:
                d["_manifest"] = f1_dati.leggi_manifest(cartella, atteso, "quello registrato dal run")
                man = d["_manifest"][0]
                d.update({"manifest_sha256": d["_manifest"][1], "job_id": man.get("job_id"), "esito": man.get("esito")})
            except (OSError, ValueError) as e:
                d["problemi"].append(str(e))
    return out


def ingressi_registrati(reg: dict, fonti: dict, non_registrati: list[dict]) -> dict:
    """Esattamente i due percorsi del pacchetto, coi digest del manifest. Nessuna lettura degli archivi."""
    file_man = {f: {x["file"]: x["sha256"] for x in d["_manifest"][0].get("file", [])}
                for f, d in fonti.items() if d.get("_manifest")}
    file_job = {fonte: [(m.get(campo) or {}).get("file", {}) for m in reg["manifest"].values()]
                for fonte, campo in (("insiemi", "insiemi"), ("corpus", "dati_f1"))}
    righe = [r for r in reg["valutazioni"] or [] if not r.get("gia_presenti")]
    diversi = [{**p, "motivo": "generazione originale non registrata"} for p in non_registrati]
    for r in righe:
        fonte = "insiemi" if r["pacchetto"] in f1_dati.PACCHETTI_PILOTA else "corpus"
        rec = file_man.get(fonte)
        attesi = set(f1_dati.file_pacchetto(r["pacchetto"]))
        file = r.get("file_pacchetto")
        if not isinstance(file, dict):
            file = {}
        for f in sorted(attesi | file.keys()):
            if f not in attesi:
                motivo = "file estraneo al pacchetto"
            elif f not in file:
                motivo = "file assente nella registrazione"
            elif rec is None or f not in rec:
                motivo = "manifest non disponibile" if rec is None else "file assente nel manifest"
            elif file[f] != rec[f]:
                motivo = "sha256 diverso"
            elif any(f in v and v[f] != rec[f] for v in file_job[fonte]):
                motivo = "sha256 diverso nel manifest del job"
            else:
                continue
            diversi.append({"passo": r["passo"], "pacchetto": r["pacchetto"], "file": f, "motivo": motivo})
    return {"righe_con_ingressi": sum(bool(r.get("file_pacchetto")) for r in righe),
            "diversi": diversi[:20], "n_diversi": len(diversi), "ok": not diversi}


def chiavi_verificate(pacchetti, chiave: Path | None, chiave_pilota: Path | None, fonti: dict
                      ) -> tuple[dict[str, list[dict]], dict]:
    """Chiavi dei soli pacchetti dati, verificate col campo file_chiave dei manifest originali; (chiavi, stato per
    chiave). Una chiave assente, non registrata o con sha256 diverso non si decodifica e il suo pacchetto resta senza
    punteggio. Vedi il modulo."""
    if chiave_pilota is not None and "riservato" in Path(chiave_pilota).parts:
        raise ValueError(f"{chiave_pilota}: la chiave del riservato non si apre")
    voci = {}
    for p in pacchetti:
        if p in f1_dati.PACCHETTI_F1:
            voci[p] = ("corpus", chiave, f"{p}/chiave.jsonl")
        elif p in f1_dati.PACCHETTI_PILOTA:
            voci["pilota-sviluppo"] = ("insiemi", chiave_pilota, "sviluppo/chiave.jsonl")
    keys: dict[str, list[dict]] = {}
    stato = {}
    for nome, (fonte, cartella, rel) in sorted(voci.items()):
        man = (fonti.get(fonte) or {}).get("_manifest")
        st: dict = {"fonte": fonte, "file": rel}
        if cartella is None:
            st["problema"] = "cartella delle chiavi non indicata"
        elif man is None:
            st["problema"] = f"manifest {fonte} non verificato"
        else:
            reg = {f["file"]: f["sha256"] for f in man[0].get("file_chiave", [])}
            path = Path(cartella) / rel
            st.update({"file": str(path), "sha256_registrato": reg.get(rel)})
            if rel not in reg:
                st["problema"] = f"non registrata nel manifest {fonte}"
            elif not path.is_file():
                st["problema"] = "file assente"
            else:
                raw = path.read_bytes()
                st["sha256"] = hashlib.sha256(raw).hexdigest()
                if st["sha256"] != reg[rel]:
                    st["problema"] = "sha256 diverso dal manifest"
                else:
                    keys[nome] = V.righe_jsonl(raw)
        st["ok"] = nome in keys
        stato[nome] = st
    if "pilota-sviluppo" in keys and "pilota-sviluppo-neutre" in pacchetti:
        keys["pilota-sviluppo-neutre"] = keys["pilota-sviluppo"]
    return keys, stato


# ---------------------------------------------------------------- un passo

def primario(s: dict, keys: dict, previsti: list[str], strutt: dict | None) -> dict:
    """Primario mm-1 del passo coi pesi di f1_selezione: punteggi esatti (frazioni) e in virgola mobile, componenti."""
    assenti = [p for p in PRIMARIO if p not in previsti]
    if assenti:
        return {"applicabile": False, "motivo": f"pacchetti del primario non previsti nel passo: {assenti}"}
    if strutt is None:
        return {"applicabile": True, "disponibile": False, "motivo": "chiavi del primario non verificate"}
    if not V.ha_primario(s):
        return {"applicabile": True, "disponibile": False, "motivo": "pacchetti del primario incompleti",
                "incompleti": [p for p in PRIMARIO if p not in s]}
    st, cont = V.stime_passo(s, keys, strutt)
    return {"applicabile": True, "disponibile": True, "punteggi": {k: float(x) for k, x in st.items()},
            "punteggi_esatti": {k: f"{x.numerator}/{x.denominator}" for k, x in st.items()},
            "componenti": {n: {"corrette": c["totale_c"], "n": c["totale_n"], "grappoli": len(c["n"])}
                           for n, c in cont.items()}}


def condizioni_ricavate(cfg: dict, generazioni: dict, previsti: list[str]) -> dict:
    """Il trainer genera greedy. Ogni pacchetto richiede la propria generazione originale a batch 1."""
    batch = sorted({r.get("generazione_batch") for r in generazioni.values()}, key=str)
    greedy = cfg.get("greedy", True) is True
    per = {}
    for nome in previsti:
        if nome in ("pilota-sviluppo", "lettere-sviluppo", *S.STILI):
            r = generazioni.get(nome, {})
            per[nome] = (greedy and r.get("greedy", True) is True and cfg.get("generazione_batch") == 1
                         and r.get("generazione_batch") == 1)
    return {"generazione_batch_config": cfg.get("generazione_batch"), "generazione_batch_registrati": batch,
            "greedy": greedy, "per_pacchetto": per, "ricavabili": bool(per) and all(per.values())}


def sintesi_passo(s: dict, keys: dict, previsti: list[str], strutt: dict | None, generazioni: dict, cond: dict) -> dict:
    # Il limite è quello della generazione, anche se la config è cambiata. Se varia, riportarlo per pacchetto.
    limiti = {n: generazioni.get(n, {}).get("max_nuovi_token") for n in s["file"]}
    valori = set(limiti.values())
    limite = next(iter(valori)) if len(valori) == 1 else None
    usc = {n: {"righe": len(rows), **V.diagnostica_uscite(rows, limiti[n]),
               **({"max_nuovi_token": limiti[n]} if limite is None else {})} for n, rows in s["_uscite"].items()}
    pacchetti = {n: V.pubblico({k: v for k, v in s[n].items() if k != "per_id"})
                 for n in sorted(previsti) + [V.RICAVATE] if n in s}
    mancanti = [n for n in previsti if s["completezza"].get(n, {}).get("senza_chiave")]
    out = {"pacchetti_previsti": previsti, "file": s["file"], "completezza": s["completezza"],
           "incompleti": s["incompleti"] + mancanti, "uscite": {"max_nuovi_token": limite, "per_pacchetto": usc},
           "primario": primario(s, keys, previsti, strutt), "pacchetti": pacchetti}
    if "supplemento-32090" in s:
        out["supplemento"] = V.supplemento(s, keys, limiti["supplemento-32090"])
    out["informazione_visiva"] = {"condizioni_scambiate_ricavate": cond,
                                  **V.coppie_domanda_identica(s, keys, ricavate=cond["per_pacchetto"])}
    return out


def righe_per_id(passo: int, s: dict, keys: dict) -> list[dict]:
    """Esito 0/1 per pacchetto e ID dei pacchetti punteggiati nel passo (f1_valutazione.corretti), coi campi descrittivi
    della chiave e, dal file di predizioni, EOS e token generati. Le scambiate hanno anche l'esito col gold
    dell'immagine mostrata, l'elenco l'insieme esatto."""
    presenti = sorted(p for p in set(f1_dati.PACCHETTI_F1) | set(f1_dati.PACCHETTI_PILOTA) | {V.RICAVATE} if p in s)
    cor = V.corretti(s, keys, tuple(presenti))
    chiave_di = {"pilota-sviluppo-neutre": "pilota-sviluppo", V.RICAVATE: SCAMBIATE}
    rows = []
    for p in presenti:
        usc = {i: (eos, t) for i, eos, t in s["_uscite"].get(p, [])}
        for k in keys[chiave_di.get(p, p)]:
            r = {"passo": passo, "pacchetto": p, "id": k["id"], "esito": cor[p][k["id"]],
                 **{c: k[c] for c in CAMPI_CHIAVE if c in k}}
            if p in (SCAMBIATE, V.RICAVATE):
                r["esito_immagine_mostrata"] = s[p]["_per_id"][k["id"]][1]
            elif p == "elenco-sviluppo":
                r["insieme_esatto"] = s[p]["_unita"]["insieme"]["elenco"][k["id"]]
            if k["id"] in usc:
                r["eos"], r["token_generati"] = usc[k["id"]]
            rows.append(r)
    return rows


# ---------------------------------------------------------------- run

def valuta(run: Path, chiave: Path | None, chiave_pilota: Path | None, scrivi_righe, cartelle: dict | None = None,
           env=None) -> dict:
    """Valutazione del run (vedi il modulo). `scrivi_righe(righe)` riceve le righe per ID di ogni passo appena
    valutato. Restituisce il risultato; `completa` dice se è una valutazione scientifica completa."""
    run = Path(run)
    reg = registri(run)
    if reg["config"] is None:
        raise ValueError(f"{run}: config.json assente, non è la cartella di un run del trainer")
    cfg = reg["config"]
    tent = esito_completato(run, reg)
    tot, info_tot = passi_totali(reg)
    attesi = pacchetti_attesi(cfg, tot)
    generazioni, discordanze = protocollo(reg, attesi)
    condizioni = {q: condizioni_ricavate(cfg, generazioni[q], attesi[q]) for q in attesi}
    pacchetti = {p for ps in attesi.values() for p in ps}
    if any(c["per_pacchetto"].get("pilota-sviluppo") for c in condizioni.values()):
        pacchetti.add(SCAMBIATE)
    fonti = sorgenti(reg, cartelle or {}, any(p in f1_dati.PACCHETTI_PILOTA for p in pacchetti), env or {})
    keys, stato_chiavi = chiavi_verificate(pacchetti, chiave, chiave_pilota, fonti)
    serve_primario = any(all(p in ps for p in PRIMARIO) for ps in attesi.values())
    strutt = S.struttura(keys) if serve_primario and all(p in keys for p in PRIMARIO) else None
    trovati = V.predizioni_per_passo(run)
    non_previsti = [{"passo": st, "pacchetto": n, "file": str(f)} for st, ps in sorted(trovati.items())
                    for n, f in sorted(ps.items()) if n not in attesi.get(st, [])]
    passi, non_registrati, righe = {}, [], 0
    for step in sorted(set(attesi) & set(trovati)):
        packs = {n: trovati[step][n] for n in attesi[step] if n in trovati[step]}
        registrati = generazioni[step]
        non_registrati += [{"passo": step, "pacchetto": n} for n in packs if n not in registrati]
        cond = condizioni[step]
        motivo = None
        if "pilota-sviluppo" not in registrati:
            motivo = "generazione originale del pilota non registrata"
        elif not cond["per_pacchetto"].get("pilota-sviluppo"):
            motivo = "generazione senza le condizioni del protocollo (greedy a batch 1)"
        s = V.valuta_passo(packs, keys, non_ricavabili=motivo)
        for n, uscite in s["_uscite"].items():
            r = registrati.get(n, {})
            if "righe" in r and r["righe"] != len(uscite):
                discordanze.append({"fonte": "valutazioni.jsonl", "passo": step, "pacchetto": n,
                                    "campo": "righe", "atteso": len(uscite), "registrato": r["righe"]})
        passi[step] = sintesi_passo(s, keys, attesi[step], strutt, registrati, cond)
        rows = righe_per_id(step, s, keys)
        scrivi_righe(rows)
        righe += len(rows)
        del s, rows
    manca = mancanze(attesi, passi)
    ingressi = ingressi_registrati(reg, fonti, non_registrati)
    servono = [f for f, d in fonti.items() if d.get("necessari")]
    controlli = {
        "addestramento_completato": tent["valido"],
        "passi_totali_coerenti": tot is not None and info_tot["coerenti"],
        "dati_registrati": all(not fonti[f]["problemi"] and fonti[f].get("_manifest") for f in servono),
        "chiavi_verificate": all(v["ok"] for v in stato_chiavi.values()),
        "protocollo_coerente": not discordanze,
        "valutazioni_complete": bool(attesi) and not manca,
        "nessun_file_non_previsto": not non_previsti,
        "predizioni_registrate_in_valutazioni": not non_registrati,
        "ingressi_registrati_nei_manifest": ingressi["ok"],
    }
    completa = all(controlli.values())
    scelto = tent["scelto"] or {}
    job_info = {str(j): {"nodo": m.get("nodo"), "gpu": m.get("gpu"), "codice": m.get("codice")}
                for j, m in reg["manifest"].items()}
    return {
        "formato": FORMATO, "run": str(run), "completa": completa, "stato": "completa" if completa else "parziale",
        "controlli": controlli, "discordanze": discordanze,
        "identita": {"nome": (reg["ricetta"] or {}).get("nome", run.name), "ricetta": reg["ricetta"] is not None,
                     "formato_config": cfg.get("formato"), "registri": reg["file"], "job": job_info,
                     "dati": {f: {k: v for k, v in d.items() if not k.startswith("_")} for f, d in fonti.items()},
                     "ingressi": ingressi},
        "addestramento": {"passi_totali": tot, "passi_totali_fonti": info_tot, "completato": tent["valido"],
                          "tentativo_scelto": scelto, "tentativi": tent},
        "generazione": {k: cfg.get(k) for k in ("generazione_batch", "max_nuovi_token", "contratto")},
        "valutazioni_previste": {str(k): v for k, v in sorted(attesi.items())},
        "chiavi": stato_chiavi, "mancanze": manca, "non_previsti": non_previsti,
        "non_registrati_in_valutazioni": non_registrati,
        "passi": {str(k): v for k, v in passi.items()},
        "costi": costi(run, reg), "righe_per_id": righe,
    }
