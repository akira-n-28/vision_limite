"""Sorgenti di shard grezzi e loro lettura verificata: configurazione e ammissione (`Source`, `make_sources`), lettura
di un'epoca di una sorgente per un worker (`epoch_samples`), rietichettature (`apply_relabel`) e validazione
(`validation_samples`). Il trainer operativo di C3 non passa di qui: legge le scene del corpus preparato. Questa lettura
serve ai collaudi dei manifest e degli shard grezzi (scripts/manifest_check.py, scripts/reader_smoke.py,
scripts/mavis_c9.py), che costruiscono gli esempi con data.build_example. Il flusso misto del vecchio trainer a shard
(MixedRowStream: campionamento pesato, buffer di mescolamento, packing, micro-batch e ripresa dallo stato dei worker) è
ritirato e si legge alla revisione d3fe696; il reader continuo che serviva al flusso (SourceReader.next, da un'epoca
all'altra, con la guardia dei worker senza campioni) alla revisione bed6e48.

Sorgenti: shard tar di un tipo (data.SAMPLE_LOADERS). Il peso della config si valida, ma la lettura non lo usa.
`epoch_samples` è un iteratore finito: legge ogni shard della sorgente una volta, in un ordine mescolato con il seed
(lo stesso a ogni lettura con lo stesso seed: quello dell'epoca 0 del reader continuo), e tiene i campioni con indice
nello shard ≡ id del worker (mod numero di worker): nessun campione è letto da due worker. Finisce con l'ultimo shard,
senza aprire l'epoca successiva; chi smette prima non legge altri record. Un worker senza campioni ammessi finisce
l'epoca senza consegnarne: i collaudi confrontano le chiavi consegnate con quelle attese. Senza manifest, i primi
`val_count` campioni dell'ultimo shard (in ordine di nome) sono di validazione: la lettura li salta e
`validation_samples` li restituisce.

Con un manifest delle ammissioni (limite_vl.manifest, S1; campi `manifest` e `split` della sorgente) si leggono
solo i record `ammesso` dello split richiesto, e la validazione è lo split dev del manifest. Gli shard di
manifest.MANIFEST_REQUIRED si leggono solo così. Ogni record consegnato deve avere gli sha256 di JSON e PNG del
manifest, controllati sui byte dello shard prima di ogni trasformazione: uno diverso è un errore contato dal reader
(`errori_manifest`), mai un passaggio silenzioso. Per UniMER, MAVIS e PixMo-Cap (manifest.TASKED), e per i sintetici
con un manifest che dichiara la politica delle domande (manifest.TASKED_BY_POLICY, S2 §2.14), il manifest va anche
identificato (`manifest_sha256`), l'ammissione vale per record e compito, esclusioni e rietichettature vengono solo dal
manifest e il reader allega al campione la decisione del record (manifest.ADMISSION_FILE), che i loader di data, la
validazione e i prompt di generazione usano allo stesso modo. I contatori (`counts`, dati da chi legge: letti, saltati
per la validazione, per il manifest con il motivo o per le liste, errori del manifest, consegnati) contano i record del
worker elaborati: tutta l'epoca, o fino all'ultimo campione consegnato se la lettura si interrompe.

Le soluzioni F2 (tipo f2_solution) si leggono come le altre sorgenti, senza la certificazione del gate: chi le usa per
il training deve verificarla con f2_records.f2_data_certification.
"""
from __future__ import annotations

import glob
import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

from .data import SAMPLE_LOADERS, iter_shard
from .manifest import Admission, ManifestError, manifest_required
from .manifest import load as load_manifest


@dataclass
class Source:
    name: str
    kind: str  # chiave di data.SAMPLE_LOADERS
    shards: list[str]  # percorsi in ordine di nome
    weight: float  # peso della config, positivo: make_sources lo valida, la lettura non lo usa
    exclude: frozenset[str] = frozenset()  # chiavi da saltare (decontaminazione, scripts/decontam.py scan)
    # rietichettature esatte (scripts/unimer_check.py, relabel.jsonl): chiave -> (etichetta attesa, nuova etichetta)
    relabel: dict[str, tuple[str, str]] | None = None
    # manifest delle ammissioni (S1): solo i record ammessi dello split richiesto, validazione dallo split dev
    admission: Admission | None = None

    @property
    def val_shard(self) -> str:
        return self.shards[-1]


def make_sources(specs: list[dict]) -> list[Source]:
    """[{name, kind, shards: glob, weight, exclude: [file], relabel: [file], manifest: cartella, manifest_sha256,
    split}] -> Source, con controlli su tipi, nomi, pesi positivi e shard presenti. `exclude` (facoltativo) elenca file
    con una chiave per riga, da saltare sempre; per f2_solution vale anche come chiave del problema (campo `problem` del
    JSON). `relabel` (facoltativo) elenca file JSONL {key, label, new_label}: il campo `label` del JSON del campione
    diventa new_label, solo se coincide con `label` (altrimenti la lista è vecchia e il reader si ferma). `manifest` e
    `split` (insieme) legano la sorgente a un manifest delle ammissioni (limite_vl.manifest.load, Manifest.admission):
    manifest mancante o incoerente, shard non registrati o diversi sono errori; gli shard di MANIFEST_REQUIRED senza
    manifest anche. `manifest_sha256`, se indicato, deve essere lo sha256 di manifest.json; per i tipi e i manifest di
    manifest.TASKED (UniMER, MAVIS, PixMo) è obbligatorio, e `exclude` e `relabel` non si accettano: esclusioni e
    rietichettature sono quelle del manifest (Manifest.relabels). Ogni manifest si legge e i suoi shard si verificano
    una volta per chiamata."""
    sources, names, manifests = [], set(), {}
    for spec in specs:
        if spec["kind"] not in SAMPLE_LOADERS:
            raise ValueError(f"sorgente {spec['name']}: tipo {spec['kind']!r} sconosciuto")
        if spec["name"] in names:
            raise ValueError(f"sorgente ripetuta: {spec['name']}")
        shards = sorted(glob.glob(spec["shards"]))
        if not shards:
            raise FileNotFoundError(f"sorgente {spec['name']}: nessuno shard per {spec['shards']}")
        if float(spec["weight"]) <= 0:
            raise ValueError(f"sorgente {spec['name']}: peso {spec['weight']}")
        names.add(spec["name"])
        exclude: set[str] = set()
        for path in spec.get("exclude", []):
            with open(path) as fh:
                exclude.update(line.strip() for line in fh if line.strip())
        relabel: dict[str, tuple[str, str]] = {}
        for path in spec.get("relabel", []):
            with open(path) as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        relabel[r["key"]] = (r["label"], r["new_label"])
        admission = None
        if "manifest" in spec or "split" in spec or "manifest_sha256" in spec:
            if not spec.get("manifest") or not spec.get("split"):
                raise ManifestError(f"sorgente {spec['name']}: 'manifest' e 'split' vanno indicati insieme")
            folder = str(spec["manifest"])
            if folder not in manifests:
                manifests[folder] = load_manifest(folder)
            m = manifests[folder]
            tasked = m.tasked_source(spec["kind"])
            if (tasked or spec.get("manifest_sha256")) and spec.get("manifest_sha256") != m.manifest_sha256:
                raise ManifestError(f"sorgente {spec['name']}: {folder}/manifest.json ha sha256 {m.manifest_sha256}, "
                                    f"la config indica {spec.get('manifest_sha256')!r} (manifest da identificare)")
            if tasked and (spec.get("exclude") or spec.get("relabel")):
                raise ManifestError(f"sorgente {spec['name']}: con il manifest di {tasked} esclusioni e rietichettature "
                                    "vengono dal manifest, non da liste della config")
            admission = m.admission(shards, spec["split"], kind=spec["kind"])
            if tasked and admission.task == "transcribe":
                relabel = m.relabels(admission)
        elif manifest_required(shards):
            raise ManifestError(f"sorgente {spec['name']}: gli shard {manifest_required(shards)[:2]} si leggono solo "
                                "con un manifest delle ammissioni (campi 'manifest' e 'split')")
        sources.append(Source(spec["name"], spec["kind"], shards, float(spec["weight"]), frozenset(exclude),
                              relabel=relabel or None, admission=admission))
    return sources


def apply_relabel(source: Source, key: str, files: dict[str, bytes]) -> dict[str, bytes]:
    """File del campione con l'etichetta sostituita se la chiave è in source.relabel; errore se l'etichetta nel JSON
    non è quella attesa dalla lista."""
    if not source.relabel or key not in source.relabel:
        return files
    old, new = source.relabel[key]
    meta = json.loads(files["json"])
    if meta.get("label") != old:
        raise RuntimeError(f"{source.name}: {key} ha etichetta {meta.get('label')!r}, la lista si aspetta {old!r}")
    meta["label"] = new
    return {**files, "json": json.dumps(meta, ensure_ascii=False).encode()}


def epoch_samples(source: Source, seed: int, worker: int, n_workers: int, val_count: int,
                  counts: Counter) -> Iterator[tuple[str, dict[str, bytes]]]:
    """Campioni (chiave, file) di un'epoca della sorgente per un worker: gli shard una volta ciascuno nell'ordine
    mescolato col seed, ognuno dal primo campione; ammissione, controlli e contatori come nel docstring del modulo."""
    # seed stringa, stabile fra processi; il suffisso /0 conserva l'ordine dell'epoca 0 del reader continuo (bed6e48)
    order = list(source.shards)
    random.Random(f"{seed}/{source.name}/0").shuffle(order)
    admission = source.admission
    for path in order:
        for index, (key, files) in enumerate(iter_shard(path)):
            if index % n_workers != worker:
                continue
            counts["letti"] += 1
            if admission is None and path == source.val_shard and index < val_count:
                counts["saltati_validazione"] += 1
                continue
            if admission is not None:
                why = admission.refusal(key)  # non ammesso, di un altro split (dev compreso), senza il compito
                if why is not None:
                    counts["saltati_manifest"] += 1
                    counts[f"saltati_manifest/{why}"] += 1
                    continue
                if admission.check(key, files) is not None:  # byte dello shard diversi da quelli ammessi
                    counts["errori_manifest"] += 1
                    continue
            if key in source.exclude:
                counts["saltati_lista"] += 1
                continue
            # i campioni F2 si chiamano <chiave>-s<k> o <chiave>-g<indice>: le liste per problema (decontaminazione,
            # esiti degli audit) valgono sulla chiave del problema scritta nel JSON
            if source.exclude and source.kind == "f2_solution" \
                    and json.loads(files["json"]).get("problem") in source.exclude:
                counts["saltati_lista"] += 1
                continue
            files = apply_relabel(source, key, files)
            if admission is not None:
                files = admission.attach(key, files)
            counts["consegnati"] += 1
            yield key, files


def validation_samples(source: Source, count: int) -> list[tuple[str, dict[str, bytes]]]:
    """I primi `count` campioni dell'ultimo shard: la parte che epoch_samples salta. Con un manifest, i primi `count`
    record ammessi dello split dev (con un compito ammesso per il tipo, per UniMER e MAVIS), nell'ordine degli shard
    della sorgente, con la decisione del manifest allegata; un record diverso da quello ammesso ferma la validazione."""
    if source.admission is not None:
        picked: list[tuple[str, dict[str, bytes]]] = []
        for path in source.shards:
            for key, files in iter_shard(path):
                if len(picked) >= count:
                    return picked
                if not source.admission.validation(key) or key in source.exclude:
                    continue
                problem = source.admission.check(key, files)
                if problem:
                    raise ManifestError(f"{source.name}: {key} di validazione: {problem}")
                picked.append((key, source.admission.attach(key, apply_relabel(source, key, files))))
        return picked
    out = []
    for index, (key, files) in enumerate(iter_shard(source.val_shard)):
        if index >= count:
            break
        if key not in source.exclude:  # la parte di validazione resta la stessa, meno i contaminati
            out.append((key, apply_relabel(source, key, files)))
    return out
