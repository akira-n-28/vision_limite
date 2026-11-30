"""Insiemi ciechi di immagini: per la revisione umana e per gli ingressi futuri del modello.

La regola è la stessa per chi risponde, revisore o modello:
- **ID.** Ogni immagine ha un ID opaco casuale di `ID_LEN` caratteri da `ALPHABET`, senza caratteri ambigui. Lo genera
  un seme che sta solo nella chiave: non dipende da compito, coppia, variante o risposta e non si ricava
  dall'identificativo della scena.
- **File.** Hanno per nome solo l'ID (`immagini/<ID>.png`) e gli stessi byte dell'originale. Nel PNG non ci sono
  metadati testuali o temporali (`TEXT_CHUNKS`). Tutti i file e le cartelle hanno la stessa data di modifica, così
  nemmeno l'ordinamento per data rivela l'ordine di generazione.
- **Ordine.** È una permutazione casuale dello stesso seme, con le immagini di uno stesso gruppo (una coppia) ad almeno
  `min_gap` posizioni.
- **Cosa vede chi risponde.** Solo ID, percorso dell'immagine e domanda (`VISIBLE_FIELDS`). Compito, coppia, variante,
  risposta attesa, file originale e sha256 stanno nella chiave, in una cartella separata. I risultati si legano alla
  chiave solo dopo, per ID.
`verify` controlla la regola su una cartella già scritta: originali presenti una volta sola e con gli stessi byte; nomi
e percorsi fatti solo di ID e di nomi fissi; contenuti mostrati senza identificativi, sha256 o parole della chiave;
ordine con i gruppi distanziati (con le statistiche di posizione); PNG senza metadati; date uniformi.
`write_model_inputs` scrive gli ingressi del modello con la stessa regola: ingressi.jsonl con ID, immagine e domanda.

Solo libreria standard.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import struct
from pathlib import Path

ALPHABET = "ACDEFHJKMNPQRTUVWXY3479"  # senza 0/O, 1/I/L, 2/Z, 5/S, 6/G, 8/B
ID_LEN = 5
VISIBLE_FIELDS = ("id", "immagine", "domanda")
KEY_FIELDS = ("id", "posizione", "immagine", "domanda", "scena", "coppia", "compito", "variante", "risposta",
              "sorgente", "sha256")
TEXT_CHUNKS = {"tEXt", "zTXt", "iTXt", "tIME", "eXIf"}  # metadati testuali o temporali: vietati nei PNG mostrati
FORBIDDEN_WORDS = ("variante", "variant", "coppia", "chiave", "atteso", "attesa", "pilota1", "sviluppo")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def opaque_ids(n: int, rng: random.Random, length: int = ID_LEN) -> list[str]:
    """n ID diversi, casuali, di `length` caratteri di ALPHABET."""
    if n > len(ALPHABET) ** length // 4:
        raise ValueError("troppi ID per la lunghezza scelta")
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        x = "".join(rng.choice(ALPHABET) for _ in range(length))
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def shuffled_order(groups: list[str], rng: random.Random, min_gap: int, tries: int = 100000) -> list[int]:
    """Permutazione casuale di range(len(groups)) in cui gli elementi dello stesso gruppo distano almeno min_gap
    posizioni: si estrae finché la condizione vale, quindi è uniforme fra le permutazioni ammesse."""
    idx = list(range(len(groups)))
    for _ in range(tries):
        rng.shuffle(idx)
        pos: dict[str, list[int]] = {}
        for p, i in enumerate(idx):
            pos.setdefault(groups[i], []).append(p)
        if all(max(v) - min(v) >= min_gap for v in pos.values() if len(v) > 1):
            return list(idx)
    raise RuntimeError(f"nessuna permutazione con distanza minima {min_gap} in {tries} tentativi")


def png_chunks(data: bytes) -> list[str]:
    """Tipi dei chunk di un PNG, nell'ordine; errore se il file non è un PNG integro."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("firma PNG assente")
    out, i = [], len(PNG_SIGNATURE)
    while i < len(data):
        if i + 8 > len(data):
            raise ValueError("chunk troncato")
        (length,) = struct.unpack(">I", data[i:i + 4])
        kind = data[i + 4:i + 8].decode("latin-1")
        out.append(kind)
        i += 12 + length
        if kind == "IEND":
            break
    if not out or out[-1] != "IEND" or i != len(data):
        raise ValueError("PNG senza IEND finale o con byte in più")
    return out


def blind(items: list[dict], seed: int, min_gap: int) -> tuple[list[dict], list[dict]]:
    """(voci mostrate nell'ordine di presentazione, voci della chiave nello stesso ordine). `items` ha per ogni immagine
    scena, coppia, compito, variante, risposta, domanda, sorgente (percorso dell'originale) e sha256."""
    rng = random.Random(seed)
    ids = opaque_ids(len(items), rng)
    order = shuffled_order([it["coppia"] for it in items], rng, min_gap)
    visible, key = [], []
    for pos, i in enumerate(order, start=1):
        it, opaque = items[i], ids[pos - 1]
        image = f"immagini/{opaque}.png"
        visible.append({"id": opaque, "immagine": image, "domanda": it["domanda"]})
        key.append({"id": opaque, "posizione": pos, "immagine": image, "domanda": it["domanda"], "scena": it["scena"],
                    "coppia": it["coppia"], "compito": it["compito"], "variante": it["variante"],
                    "risposta": it["risposta"], "sorgente": str(it["sorgente"]), "sha256": it["sha256"]})
    return visible, key


def write_images(root: Path, key: list[dict]) -> None:
    """Copia ogni originale in root/<immagine> con gli stessi byte (senza conservare data e permessi dell'originale)."""
    for k in key:
        dest = root / k["immagine"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copyfile(k["sorgente"], dest)


def set_times(root: Path, when: float) -> None:
    """Stessa data di accesso e modifica per tutti i file e le cartelle sotto root, root compresa."""
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        os.utime(path, (when, when))
    os.utime(root, (when, when))


def write_model_inputs(root: Path, visible: list[dict]) -> Path:
    """Ingressi del modello con la stessa regola: ingressi.jsonl (una riga per immagine, nell'ordine mescolato) con i
    soli campi VISIBLE_FIELDS; le immagini con l'ID come nome si scrivono con write_images."""
    path = root / "ingressi.jsonl"
    if path.exists():
        raise FileExistsError(path)
    with open(path, "w", encoding="utf-8") as fh:
        for v in visible:
            fh.write(json.dumps({k: v[k] for k in VISIBLE_FIELDS}, ensure_ascii=False) + "\n")
    return path


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if not sx or not sy:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def verify(root: Path, visible: list[dict], key: list[dict], items: list[dict], min_gap: int, fixed_files: set[str],
           data_file: str | None = None) -> dict:
    """Controlli della regola su una cartella scritta. `fixed_files`: file ammessi oltre alle immagini (percorsi
    relativi); `data_file`: file .js o .jsonl con le voci mostrate, da rileggere. Restituisce {nome: {ok, dettaglio}}."""
    checks: dict[str, dict] = {}

    def add(name: str, ok: bool, detail) -> None:
        checks[name] = {"ok": bool(ok), "dettaglio": detail}

    # 1. ogni originale una sola volta, con gli stessi byte
    def digest_of(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    scenes = [k["scena"] for k in key]
    want = sorted(it["scena"] for it in items)
    dup = sorted({s for s in scenes if scenes.count(s) > 1})
    wrong = [k["id"] for k in key
             if digest_of(root / k["immagine"]) != k["sha256"] or digest_of(Path(k["sorgente"])) != k["sha256"]]
    digests = [k["sha256"] for k in key]
    add("originali_una_volta", sorted(scenes) == want and not dup and not wrong and len(set(digests)) == len(digests),
        {"immagini": len(key), "originali": len(items), "ripetute": dup, "byte_diversi": wrong,
         "sha256_distinti": len(set(digests))})

    # 2. nomi e percorsi
    ids = [v["id"] for v in visible]
    id_re = re.compile(f"^[{ALPHABET}]{{{ID_LEN}}}$")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    allowed = set(fixed_files) | {f"immagini/{i}.png" for i in ids}
    extra, missing = sorted(set(files) - allowed), sorted(allowed - set(files))
    tokens = set(want) | {it["coppia"] for it in items} | {Path(it["sorgente"]).name for it in items}
    tokens |= {Path(it["sorgente"]).stem for it in items}
    leaky = [f for f in files if any(t.lower() in f.lower() for t in tokens)
             or any(w in f.lower() for w in FORBIDDEN_WORDS) or re.search(r"-[ab]\.png$", f)]
    bad_ids = [i for i in ids if not id_re.match(i)]
    add("nomi_e_percorsi", not extra and not missing and not leaky and not bad_ids and len(set(ids)) == len(ids)
        and [v["immagine"] for v in visible] == [f"immagini/{i}.png" for i in ids],
        {"file": len(files), "in_piu": extra, "mancanti": missing, "con_identificativi": leaky, "id_non_validi": bad_ids})

    # 3. contenuti mostrati: niente identificativi, sha256, nomi originali o parole della chiave
    texts = [f for f in files if not f.endswith(".png")]
    found = {}
    for f in texts:
        content = (root / f).read_text(encoding="utf-8").lower()
        hits = sorted({t for t in tokens if t.lower() in content} | {d[:16] for d in digests if d in content}
                      | {w for w in FORBIDDEN_WORDS if w in content})
        if hits:
            found[f] = hits[:10]
    fields_ok, data_ok = all(set(v) == set(VISIBLE_FIELDS) for v in visible), True
    if data_file:
        raw = (root / data_file).read_text(encoding="utf-8")
        if data_file.endswith(".jsonl"):
            shown = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            shown = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["voci"]
        data_ok = shown == visible and all(set(v) == set(VISIBLE_FIELDS) for v in shown)
    add("contenuti_mostrati", not found and fields_ok and data_ok,
        {"file_di_testo": texts, "con_identificativi": found, "campi": list(VISIBLE_FIELDS), "dati_riletti": data_ok})

    # 4. ordine: gruppi distanziati; statistiche di posizione rispetto a variante, compito e coppia
    pos = {k["scena"]: k["posizione"] for k in key}
    gaps = {}
    for k in key:
        gaps.setdefault(k["coppia"], []).append(k["posizione"])
    gap_min = min((max(v) - min(v) for v in gaps.values() if len(v) > 1), default=None)
    by_pair = {}
    for k in key:
        by_pair.setdefault(k["coppia"], {})[k["variante"]] = k["posizione"]
    a_first = sum(1 for v in by_pair.values() if "a" in v and "b" in v and v["a"] < v["b"])
    tasks = sorted({k["compito"] for k in key})
    positions = [float(k["posizione"]) for k in key]
    stats = {"distanza_minima_nel_gruppo": gap_min, "richiesta": min_gap,
             "a_prima_di_b": f"{a_first} su {sum(1 for v in by_pair.values() if len(v) == 2)}",
             "correlazione_posizione_variante": _round(_pearson(positions, [float(k["variante"] == "b") for k in key])),
             "correlazione_posizione_compito": _round(_pearson(positions, [float(tasks.index(k["compito"])) for k in key])),
             "correlazione_posizione_scena": _round(_pearson(positions, [float(want.index(k["scena"])) for k in key])),
             "correlazione_id_alfabetico_variante": _round(_pearson([float(sorted(ids).index(k["id"])) for k in key],
                                                                    [float(k["variante"] == "b") for k in key]))}
    add("ordine", gap_min is not None and gap_min >= min_gap and sorted(pos.values()) == list(range(1, len(key) + 1)),
        stats)

    # 5. PNG senza metadati testuali o temporali
    chunks, bad_png = {}, []
    for i in ids:
        try:
            kinds = png_chunks((root / f"immagini/{i}.png").read_bytes())
        except (OSError, ValueError) as exc:
            bad_png.append(f"{i}: {exc}")
            continue
        chunks[",".join(sorted(set(kinds)))] = chunks.get(",".join(sorted(set(kinds))), 0) + 1
        if TEXT_CHUNKS & set(kinds):
            bad_png.append(f"{i}: {sorted(TEXT_CHUNKS & set(kinds))}")
    add("png_senza_metadati", not bad_png, {"tipi_di_chunk": chunks, "problemi": bad_png})

    # 6. date uniformi
    times = {round(p.stat().st_mtime, 3) for p in [root, *root.rglob("*")]}
    add("date_uniformi", len(times) == 1, {"date_diverse": len(times)})
    return checks


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)
