"""Dati del trainer comune ai tre encoder del pilota 1 (docs/SCHEDA_PILOTA_1.md §8), dagli insiemi del job 31880.

**Addestramento.** `coppie.jsonl` contiene tutti gli insiemi con le risposte. `scene_addestramento` filtra
`insieme == "addestramento"` riga per riga, prima di leggere qualunque altro campo, e solo dopo costruisce le scene; delle
altre righe conta solo l'insieme. Controlla prefissi, coppie per compito, varianti a e b e PNG in `png/addestramento.tar`
con lo sha256 registrato. `ordine` mescola le sole scene filtrate, un'epoca dopo l'altra, col seme; `lotti` taglia il
flusso in passi di `esempi_per_passo` scene. `verifica_consumati` controlla le scene effettivamente usate: tutte di
addestramento, ciascuna esattamente una volta per epoca.

**Valutazione.** Il modello riceve solo immagine e domanda: `ingressi_valutazione` legge `valutazione/<insieme>/
ingressi.jsonl` (o `ingressi_neutri.jsonl`) e accetta solo i campi id, immagine e domanda; le immagini vengono dal tar
del pacchetto, col solo ID nel nome. Le predizioni (`scrivi_predizioni`) hanno l'ID opaco e il testo generato, senza
risposte; si uniscono alla chiave solo dopo l'inferenza (pilota1_correttore.metriche_esecuzione, scripts/pilota1_punteggio.py).
Il file definitivo compare solo completo (temporaneo nella stessa cartella, poi un hard link che non sovrascrive);
`stato_predizioni` dice in ripresa se un file è completo per gli ID attesi, troncato, un prefisso o estraneo.

**Contratto di risposta** (`CONTRATTI`). `f1-prefill-vuoto` è quello del passo tecnico del job 31878: prefill
`<think></think>` senza label, poi la risposta aperta del gold con label e `<|endoftext|>`; in valutazione lo stesso
prefill dopo il prompt di generazione. È provvisorio finché Davide non fissa il contratto D3. `esempio` accetta solo
i contratti di CONTRATTI; `prompt` prepara lo stesso prompt di generazione con un prefill esplicito, anche di sola
inferenza (il `<think>` aperto di scripts/algebra_grafico.py), che non diventa un contratto di addestramento.

Solo libreria standard, Pillow e numpy; il processore (LimiteVLProcessor) arriva da chi chiama.
"""
from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import random
import secrets
import tarfile
from collections import Counter
from pathlib import Path

TASKS = ("quadrant", "coords", "intersections")
SPLIT = "addestramento"
PREFISSO = "pilota1-addestramento-"
COPPIE_PER_COMPITO = 600
CAMPI_INGRESSI = ("id", "immagine", "domanda")
CONTRATTI = {"f1-prefill-vuoto": "<think></think>"}  # contratto -> prefill senza label
SOGLIA_GRADI, SOGLIA_PX = 10.0, 5.0  # coppie segnalate per incroci stretti o quasi contatti (job 31880)
SEGNALATE_ATTESE = {"sviluppo": 5, "riservato": 8}  # dal rapporto del job 31880


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scene_addestramento(coppie: Path, coppie_per_compito: int = COPPIE_PER_COMPITO,
                        prefisso: str = PREFISSO) -> tuple[list[dict], dict]:
    """(scene di addestramento in ordine di file, conteggi). Una scena: scena, coppia, compito, variante, domanda,
    risposta, membro del tar, sha256 e dimensioni del PNG. Le righe degli altri insiemi si contano senza leggerne altro."""
    scenes: list[dict] = []
    others: Counter = Counter()
    with open(coppie, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["insieme"] != SPLIT:  # filtro prima di ogni altro campo
                others[row["insieme"]] += 1
                continue
            if not row["coppia"].startswith(prefisso) or row["compito"] not in TASKS:
                raise ValueError(f"coppia di addestramento inattesa: {row['coppia']} ({row['compito']})")
            variants = [v["variante"] for v in row["varianti"]]
            if variants != ["a", "b"]:
                raise ValueError(f"{row['coppia']}: varianti {variants}")
            for v in row["varianti"]:
                if not v["scena"].startswith(row["coppia"]) or v["png"]["tar"] != f"png/{SPLIT}.tar":
                    raise ValueError(f"{v['scena']}: scena o tar fuori dall'addestramento")
                scenes.append({"scena": v["scena"], "coppia": row["coppia"], "compito": row["compito"],
                               "variante": v["variante"], "domanda": v["domanda"], "risposta": v["risposta"],
                               "membro": v["png"]["membro"], "sha256": v["png"]["sha256"],
                               "dimensioni": list(v["png"]["dimensioni"])})
    pairs = Counter(s["compito"] for s in scenes if s["variante"] == "a")
    names = [s["scena"] for s in scenes]
    if len(set(names)) != len(names):
        raise ValueError("scene di addestramento ripetute")
    if any(pairs.get(t, 0) != coppie_per_compito for t in TASKS):
        raise ValueError(f"coppie di addestramento per compito {dict(pairs)}, attese {coppie_per_compito}")
    return scenes, {"scene": len(scenes), "coppie_per_compito": dict(pairs), "righe_di_altri_insiemi": dict(others)}


def carica_png(tar_path: Path, scenes: list[dict]) -> dict[str, bytes]:
    """scena -> byte del PNG dal tar, con lo sha256 registrato; errore se manca un membro o un byte è diverso."""
    want = {s["membro"]: s for s in scenes}
    out: dict[str, bytes] = {}
    with tarfile.open(tar_path) as tar:
        for member in tar:
            s = want.get(member.name)
            if s is None:
                continue
            data = tar.extractfile(member).read()
            if sha256_bytes(data) != s["sha256"]:
                raise ValueError(f"{member.name}: sha256 diverso da coppie.jsonl")
            out[s["scena"]] = data
    missing = sorted(set(s["scena"] for s in scenes) - set(out))
    if missing:
        raise ValueError(f"{len(missing)} PNG mancanti nel tar, per esempio {missing[:3]}")
    return out


def ordine(scenes: list[dict], seme: int, epoche: int) -> list[str]:
    """Flusso delle scene: per ogni epoca una permutazione delle sole scene date, col seme e il numero dell'epoca."""
    names = sorted(s["scena"] for s in scenes)
    out: list[str] = []
    for epoch in range(epoche):
        perm = list(names)
        random.Random(f"pilota1/{seme}/{epoch}").shuffle(perm)
        out.extend(perm)
    return out


def lotti(flusso: list[str], esempi_per_passo: int) -> list[list[str]]:
    """Il flusso a passi consecutivi di esempi_per_passo scene; l'ultimo può essere più corto."""
    return [flusso[i:i + esempi_per_passo] for i in range(0, len(flusso), esempi_per_passo)]


def verifica_consumati(consumati: list[str], scenes: list[dict], epoche: int) -> dict:
    """Le scene effettivamente usate: tutte di addestramento, ciascuna esattamente `epoche` volte."""
    allowed = {s["scena"] for s in scenes}
    counts = Counter(consumati)
    foreign = sorted(x for x in counts if x not in allowed)
    wrong = sorted(x for x in allowed if counts.get(x, 0) != epoche)
    by_task = Counter(s["compito"] for s in scenes for _ in range(counts.get(s["scena"], 0)))
    return {"consumate": len(consumati), "distinte": len(counts), "fuori_addestramento": foreign[:10],
            "con_conteggio_diverso_da_epoche": len(wrong), "per_compito": dict(by_task),
            "prefissi": sorted({x.rsplit("-", 3)[0] + "-" for x in counts}),
            "sha256_sequenza": sha256_bytes("\n".join(consumati).encode()),
            "ok": not foreign and not wrong and len(consumati) == epoche * len(allowed)}


def coppia_segnalata(row: dict, soglia_gradi: float = SOGLIA_GRADI, soglia_px: float = SOGLIA_PX) -> bool:
    """Coppia di intersections con almeno una variante con un angolo d'incrocio sotto soglia_gradi o, senza incroci,
    con i tratti più vicini di soglia_px (controllo indipendente del job 31880; stessa regola della selezione per la
    revisione, scripts/pilota1_revisione_selezione.py)."""
    for v in row["varianti"]:
        ind = v["indipendente"]
        dist = ind.get("distanza_minima_px")
        if any(a < soglia_gradi for a in ind.get("angoli_incrocio_gradi", [])) or (dist is not None and dist < soglia_px):
            return True
    return False


def coppie_segnalate(coppie: Path, insieme: str, soglia_gradi: float = SOGLIA_GRADI,
                     soglia_px: float = SOGLIA_PX, *, letti: bytes | None = None) -> set[str]:
    """Coppie segnalate di un insieme: si leggono solo le righe di quell'insieme e di intersections, dopo aver letto i
    due campi (al punteggio, dopo l'inferenza)."""
    out = set()
    with (open(coppie, encoding="utf-8") if letti is None else io.BytesIO(letti)) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["insieme"] != insieme or row["compito"] != "intersections":
                continue
            if coppia_segnalata(row, soglia_gradi, soglia_px):
                out.add(row["coppia"])
    return out


def messaggi(domanda: str, risposta: str | None = None, contratto: str | None = None) -> list[dict]:
    """Messaggi del processore: immagine e domanda; in addestramento la risposta del gold col prefill del contratto."""
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": domanda}]}
    if risposta is None:
        return [user]
    return [user, {"role": "assistant", "content": risposta, "prefill": CONTRATTI[contratto]}]


def immagine(data: bytes):
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def esempio(processor, data: bytes, domanda: str, risposta: str | None, contratto: str):
    """Example alla risoluzione nativa (max_patches = patch esatte dell'immagine), nell'ordine delle patch del
    processore. Con risposta=None è il prompt di generazione (prompt) col prefill del contratto, senza label."""
    if risposta is None:
        return prompt(processor, data, domanda, CONTRATTI[contratto])
    from .processing import exact_patches

    image = immagine(data)
    return processor.encode(messaggi(domanda, risposta, contratto), [image],
                            max_patches=exact_patches(image.height, image.width))


def prompt(processor, data: bytes, domanda: str, prefill: str):
    """Prompt di generazione alla risoluzione nativa, come esempio: immagine e domanda, poi `prefill` subito dopo il
    prompt del template, tutto senza label."""
    from .processing import exact_patches

    image = immagine(data)
    return processor.encode(messaggi(domanda), [image], max_patches=exact_patches(image.height, image.width),
                            add_generation_prompt=True, prefill=prefill)


def ingressi_valutazione(path: Path, letti: bytes | None = None) -> list[dict]:
    """Righe di ingressi.jsonl o ingressi_neutri.jsonl: solo id, immagine e domanda, ID unici. `letti`: i byte del
    file già letti (e verificati) da chi chiama, al posto di una nuova lettura."""
    testo = path.read_text(encoding="utf-8") if letti is None else letti.decode("utf-8")
    rows = [json.loads(x) for x in testo.splitlines() if x.strip()]
    bad = [r.get("id") for r in rows if tuple(sorted(r)) != tuple(sorted(CAMPI_INGRESSI))]
    if bad:
        raise ValueError(f"{path}: righe con campi diversi da {CAMPI_INGRESSI}: {bad[:5]}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: ID ripetuti")
    return rows


def immagini_tar(tar_path: Path, nomi: set[str], letti: bytes | None = None) -> dict[str, bytes]:
    """membro -> byte per i membri richiesti del tar del pacchetto; errore se ne manca uno. `letti`: i byte del tar già
    letti (e verificati) da chi chiama, al posto di una nuova lettura."""
    out: dict[str, bytes] = {}
    with tarfile.open(tar_path, fileobj=None if letti is None else io.BytesIO(letti)) as tar:
        for member in tar:
            if member.name in nomi:
                out[member.name] = tar.extractfile(member).read()
    if set(nomi) - set(out):
        raise ValueError(f"{tar_path}: mancano {sorted(set(nomi) - set(out))[:3]}")
    return out


CAMPI_PREDIZIONE = ("id", "testo", "eos", "token_generati")


def campi_predizione_validi(r) -> bool:
    return isinstance(r, dict) and not set(r) - set(CAMPI_PREDIZIONE) and {"id", "testo"} <= set(r)


def scrivi_predizioni(path: Path, righe: list[dict]) -> None:
    """predizioni.jsonl (file nuovo): una riga per ID con id, testo, eos e token_generati, nient'altro. Le righe vanno in
    un temporaneo nascosto della stessa cartella (.<nome>.<pid>-<casuale>.tmp, che non finisce in .jsonl); il nome
    definitivo compare solo dopo che tutte le righe sono scritte e il temporaneo è sincronizzato e chiuso, con un hard
    link che non sovrascrive. Un file definitivo già presente dà FileExistsError e resta com'è. Su ogni errore (campi,
    serializzazione, I/O, pubblicazione) il temporaneo si toglie e il file definitivo non c'è; un temporaneo lasciato da
    un processo ucciso ha un nome suo e non impedisce una nuova scrittura."""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(errno.EEXIST, "predizioni già presenti", str(path))
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            for r in righe:
                if not campi_predizione_validi(r):
                    raise ValueError(f"predizione con campi {sorted(r)}")
                fh.write(json.dumps({k: r[k] for k in CAMPI_PREDIZIONE if k in r}, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def stato_predizioni(path: Path, ids: list[str]) -> dict:
    """Stato di un file di predizioni rispetto agli ID attesi del pacchetto, nell'ordine, per la ripresa:
    - "assente": il file non c'è;
    - "completo": una riga per ID atteso, nello stesso ordine, ciascuna coi campi di scrivi_predizioni e chiusa da a capo;
    - "troncato": le righe chiuse da a capo sono valide e coi primi ID attesi, poi un record senza a capo (scrittura
      interrotta, col codice che scriveva direttamente nel file definitivo);
    - "prefisso": righe valide coi soli primi ID attesi (anche nessuna: file vuoto).
    Un file che non è del pacchetto dà ValueError: righe in più, una riga chiusa da a capo che non si decodifica o con
    campi o ID diversi da quelli attesi in quella posizione (anche con lo stesso numero di righe). Gli errori di lettura
    (permessi, I/O) arrivano a chi chiama."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {"stato": "assente", "righe_valide": 0}
    righe = data.split(b"\n")
    coda = righe.pop()  # dopo l'ultimo a capo: vuota se il file finisce con a capo
    if len(righe) > len(ids) or (coda and len(righe) == len(ids)):
        raise ValueError(f"{path}: {len(righe)} righe{' e un record in più' if coda else ''}, attese {len(ids)}: "
                         "non è il file del pacchetto")
    for i, b in enumerate(righe):
        try:
            r = json.loads(b.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: riga {i + 1} non decodificabile ({exc}): non è il file del pacchetto") from None
        if not campi_predizione_validi(r):
            raise ValueError(f"{path}: riga {i + 1} con campi {sorted(r) if isinstance(r, dict) else type(r).__name__}: "
                             "non è il file del pacchetto")
        if r["id"] != ids[i]:
            raise ValueError(f"{path}: riga {i + 1} con ID {r['id']!r}, atteso {ids[i]!r}: non è il file del pacchetto")
    stato = "troncato" if coda else "completo" if len(righe) == len(ids) else "prefisso"
    return {"stato": stato, "righe_valide": len(righe)}


def leggi_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
