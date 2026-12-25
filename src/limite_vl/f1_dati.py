"""Dati del primo run F1 per il trainer comune (scripts/pilota1_addestramento.py, formato di config `limite-vl-f1/1`),
dalla cartella scritta da scripts/f1_mix.py prepara:
- `selezione.jsonl`: una riga per scena di training, con la sola domanda scelta e la sua risposta;
- `png/addestramento.tar`: i PNG delle scene, col nome `<scena>.png`;
- `valutazione/<pacchetto>/ingressi.jsonl` e `immagini.tar`: pacchetti con ID opachi, senza risposte (le chiavi stanno
  in una cartella separata);
- `manifest.json`: sha256 di ogni file (`file`) ed esito della preparazione.

Le scene hanno gli stessi campi di quelle del pilota (pilota1_dati.scene_addestramento), quindi ordine, lotti, esempi,
PNG e verifica delle scene consumate sono quelli del pilota.

Solo libreria standard.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from . import f1_mix
from . import provenance

FILE_INSIEMI = ("coppie.jsonl", "png/addestramento.tar")
CAMPI_SELEZIONE = ("scena", "record_id", "gruppo", "famiglia", "compito", "capacita", "indice", "domanda", "risposta",
                   "opzioni", "membro", "sha256", "dimensioni")
# Formato 2 (mix della continuazione, scripts/f1_continuazione.py): scene di origini diverse; coppia e variante per le
# coppie controfattuali, null per il mix F1 ampio.
CAMPI_SELEZIONE_2 = ("scena", "origine", "coppia", "variante", "famiglia", "compito", "capacita", "domanda", "risposta",
                     "opzioni", "membro", "sha256", "dimensioni")
# Confronto F1 da zero (scripts/f1_zero.py): elenco delle etichette sulle immagini delle coppie con le lettere (coppie
# intere) e su scene coord del mix ampio, con una scena propria (<scena>-elenco) e lo stesso PNG.
# Mix multimodale (scripts/f1_mm.py, limite_vl.mm_mix): grafici, formule e pagine nuovi (mm-1, a coppie mm-coppie-1) e
# gli esempi di addestramento del campione 32078 (campione-mm-32078, a coppie campione-mm-32078-coppie).
ORIGINI_COPPIE = ("pilota1-31880", "lettere-1", "elenco-lettere-1", "mm-coppie-1", "campione-mm-32078-coppie")
ALGEBRA = "recupero-c3-1"
PREVENZIONE = "prevenzione-c3"
COMPITI_PREVENZIONE = ("algebra/lettura", "algebra/estrazione", "algebra/figura", "algebra/premesse")
CAMPI_PASSAGGI = CAMPI_SELEZIONE_2 + ("passaggio",)
COMPITI_ALGEBRA = ("algebra/somma", "algebra/prodotto")
ORIGINI = ORIGINI_COPPIE + ("f1-proiettore-1", "elenco-ampio-1", "mm-1", "campione-mm-32078", ALGEBRA)
PACCHETTI_MM = ("mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090")
PACCHETTI_F1 = ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo", "pilota-sviluppo-scambiate",
                "lettere-sviluppo", "elenco-sviluppo") + PACCHETTI_MM
PACCHETTI_PILOTA = ("pilota-sviluppo", "pilota-sviluppo-neutre")  # dagli insiemi del job 31880


def scene_selezione(path: Path) -> tuple[list[dict], dict]:
    """(scene di training nell'ordine del file, conteggi), nel formato 1 (CAMPI_SELEZIONE, primo run F1) o 2
    (CAMPI_SELEZIONE_2, mix della continuazione), lo stesso per tutte le righe. Errore per campi mancanti o in più,
    scene ripetute, compiti esclusi o sconosciuti, membro del tar diverso da <scena>.png, origine sconosciuta, coppia e
    variante incoerenti con l'origine."""
    scenes, problems = [], []
    seen: set[str] = set()
    fields = None
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            keys = tuple(sorted(row))
            if fields is None and keys in (tuple(sorted(CAMPI_SELEZIONE)), tuple(sorted(CAMPI_SELEZIONE_2)),
                                           tuple(sorted(CAMPI_PASSAGGI))):
                fields = keys
            if keys != fields:
                problems.append(f"riga {n}: campi {sorted(row)}")
                continue
            if row["scena"] in seen:
                problems.append(f"riga {n}: scena {row['scena']} ripetuta")
            seen.add(row["scena"])
            capacita = f1_mix.CAPACITA_DI.get(row["compito"])
            if "passaggio" in row:
                if type(row["passaggio"]) is not int or row["passaggio"] not in (1, 2):
                    problems.append(f"riga {n}: passaggio")
                if row["origine"] == PREVENZIONE:
                    if (row["compito"] in COMPITI_PREVENZIONE and row["famiglia"] == "algebra-grafico"
                            and row["variante"] is None and row["opzioni"] is None):
                        capacita = "algebra dal grafico"
                    else:
                        problems.append(f"riga {n}: metadati prevenzione")
            if row.get("origine") == ALGEBRA:
                capacita = "algebra dal grafico" if row["compito"] in COMPITI_ALGEBRA else None
                if row["famiglia"] != "algebra-grafico" or row["variante"] is not None or row["opzioni"] is not None:
                    problems.append(f"riga {n}: metadati algebra incoerenti")
            if row["compito"] in f1_mix.ESCLUSI or capacita is None:
                problems.append(f"riga {n}: compito {row['compito']}")
            if row["membro"] != f"{row['scena']}.png" or row["capacita"] != capacita:
                problems.append(f"riga {n}: membro o capacità incoerenti")
            if "origine" in row:
                pair = row["origine"] in ORIGINI_COPPIE
                origini = ORIGINI + (PREVENZIONE,) if "passaggio" in row else ORIGINI
                if row["origine"] not in origini or pair != (row["coppia"] is not None) \
                        or (row["variante"] in ("a", "b")) != pair:
                    problems.append(f"riga {n}: origine {row['origine']!r} con coppia {row['coppia']!r} e variante "
                                    f"{row['variante']!r}")
            scenes.append(row)
    if problems:
        raise ValueError(f"{path}: {len(problems)} problemi, per esempio {problems[:3]}")
    counts = {"scene": len(scenes), "per_compito": dict(sorted(Counter(s["compito"] for s in scenes).items())),
              "per_capacita": dict(sorted(Counter(s["capacita"] for s in scenes).items())),
              "per_famiglia": dict(sorted(Counter(s["famiglia"] for s in scenes).items())),
              "immagini_distinte": len({s["sha256"] for s in scenes})}
    if fields == tuple(sorted(CAMPI_SELEZIONE)):
        counts["gruppi"] = len({s["gruppo"] for s in scenes})
    else:
        counts["formato"] = 3 if fields == tuple(sorted(CAMPI_PASSAGGI)) else 2
        counts["per_origine"] = dict(sorted(Counter(s["origine"] for s in scenes).items()))
        counts["coppie"] = dict(sorted(Counter(s["origine"] for s in scenes if s["variante"] == "a").items()))
    return scenes, counts


def flusso_sha256(scenes: list[dict], seme: int, epoche: int) -> str:
    """sha256 del flusso delle scene del trainer (pilota1_dati.ordine), una scena per riga."""
    from . import pilota1_dati

    return pilota1_dati.sha256_bytes("\n".join(pilota1_dati.ordine(scenes, seme, epoche)).encode())


def verifica_ordine(cartella: Path, scenes: list[dict], cfg: dict) -> dict:
    """Il flusso che il trainer costruisce (seme ed epoche della config) uguale a quello registrato dalla preparazione
    nel campo `ordine` di manifest.json: stessi minibatch nello stesso ordine in ogni run che usa la cartella."""
    manifest = json.loads((cartella / "manifest.json").read_text(encoding="utf-8"))
    rec = manifest.get("ordine") or {}
    if scenes and "passaggio" in scenes[0]:
        from . import piano
        got = piano.costruisci(scenes, cfg["seme"], cfg["epoche"], cfg["esempi_per_passo"]).identita()["sha256_flusso"]
    else:
        got = flusso_sha256(scenes, cfg["seme"], cfg["epoche"])
    want = {"seme": cfg["seme"], "epoche": cfg["epoche"], "esempi_per_passo": cfg["esempi_per_passo"]}
    if any(rec.get(k) != v for k, v in want.items()) or rec.get("sha256_flusso") != got:
        raise ValueError(f"{cartella}: ordine registrato {rec} diverso da quello della config ({want}, sha256 {got[:16]})")
    return {**rec, "verificato": True}


def leggi_manifest(cartella: Path, atteso: str | None = None, dove: str = "quello atteso") -> tuple[dict, str]:
    """(contenuto, sha256) di <cartella>/manifest.json da una sola lettura: lo sha256 è quello dei byte letti e, con
    `atteso` (per esempio corpus.manifest_sha256 della ricetta), deve essergli uguale prima che il JSON si interpreti
    dagli stessi byte; ValueError coi due valori altrimenti."""
    path = Path(cartella) / "manifest.json"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if atteso is not None and digest != atteso:
        raise ValueError(f"{path}: sha256 {digest} diverso da {dove}, {atteso}")
    return json.loads(raw.decode("utf-8")), digest


def sha256_registrati(cartella: Path, manifest: tuple[dict, str], nomi, dove: str,
                      letti: dict[str, bytes] | None = None, *, campo: str = "file") -> dict[str, str]:
    """nome -> sha256 dei file `nomi` di <cartella>, ciascuno uguale a quello del campo `file` o `file_chiave` del manifest (contenuto,
    sha256); ValueError al primo diverso o non registrato, col percorso, i due digest e lo sha256 del manifest. Comune
    al corpus (verifica_file) e agli insiemi (verifica_file_insiemi). `letti`: riceve i byte di ogni file, letto una
    volta per intero, perché chi chiama interpreti gli stessi byte verificati (pacchetti di valutazione); senza, sha256
    a blocchi."""
    contenuto, sha = manifest
    recorded = {f["file"]: f["sha256"] for f in contenuto[campo]}
    out = {}
    for name in nomi:
        path = Path(cartella) / name
        if letti is None:
            digest = provenance.sha256_file(path)
        else:
            letti[name] = path.read_bytes()
            digest = hashlib.sha256(letti[name]).hexdigest()
        if recorded.get(name) != digest:
            raise ValueError(f"{path}: sha256 {digest[:16]} diverso dal manifest {dove} (sha256 {sha[:16]}), che "
                             + (f"registra {recorded[name][:16]}" if name in recorded else "non lo registra"))
        out[name] = digest
    return out


def verifica_chiavi(dati: Path, chiavi: Path, pacchetti, *, proiettore: bool = False) -> None:
    """Verifica solo i file dei pacchetti da copiare, compresi semi e coppie se presenti."""
    man = leggi_manifest(dati)
    if proiettore and "file_chiave" not in man[0]:  # formato originale di proiettore-1
        return
    if "file_chiave" not in man[0]:
        raise ValueError(f"{dati}: manca file_chiave")
    registrati = {r["file"] for r in man[0]["file_chiave"]}
    nomi = [f"{p}/{n}" for p in pacchetti for n in ("chiave.jsonl", "seme.json", "coppie.jsonl")
            if n == "chiave.jsonl" or f"{p}/{n}" in registrati or (chiavi / p / n).is_file()]
    sha256_registrati(chiavi, man, nomi, "delle chiavi", campo="file_chiave")


def verifica_file_insiemi(insiemi: Path, nomi=FILE_INSIEMI, manifest: tuple[dict, str] | None = None,
                          letti: dict[str, bytes] | None = None) -> dict:
    """sha256 dei file usati uguali a quelli del manifest degli insiemi (campo file), senza requisiti sull'esito.
    `manifest`: (contenuto, sha256) già restituiti da leggi_manifest; senza, il manifest si legge qui.
    `letti`: come in sha256_registrati."""
    contenuto, sha = leggi_manifest(insiemi) if manifest is None else manifest
    return {"manifest_sha256": sha, "job_insiemi": contenuto.get("job_id"),
            "file": sha256_registrati(insiemi, (contenuto, sha), nomi, "degli insiemi", letti)}


def verifica_file(cartella: Path, nomi, manifest: tuple[dict, str] | None = None,
                  letti: dict[str, bytes] | None = None) -> dict:
    """sha256 dei file indicati uguali al manifest della preparazione, che deve essere conforme. `manifest`: (contenuto,
    sha256) già restituiti da leggi_manifest, per esempio col digest della ricetta; senza, il manifest si legge qui.
    `letti`: come in sha256_registrati."""
    contenuto, sha = leggi_manifest(cartella) if manifest is None else manifest
    if contenuto.get("esito") != "conforme":
        raise ValueError(f"{cartella}/manifest.json: esito {contenuto.get('esito')!r}")
    return {"manifest_sha256": sha, "job_preparazione": contenuto.get("job_id"),
            "file": sha256_registrati(cartella, (contenuto, sha), nomi, "della preparazione", letti)}


def file_pacchetto(nome: str) -> tuple[str, str]:
    """Percorsi relativi al corpus F1 o, per i due pacchetti del pilota, agli insiemi."""
    if nome == "pilota-sviluppo-neutre":
        return "valutazione/sviluppo/ingressi_neutri.jsonl", "valutazione/sviluppo/neutre.tar"
    if nome == "pilota-sviluppo":
        nome = "sviluppo"
    return f"valutazione/{nome}/ingressi.jsonl", f"valutazione/{nome}/immagini.tar"
