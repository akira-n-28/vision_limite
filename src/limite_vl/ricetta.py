"""Ricetta di un run per l'ingresso unico del training: `sbatch slurm/train.sbatch config/runs/<run>.json`, formato
`limite-vl-ricetta/1`. Un solo JSON identifica tutto il run; Slurm aggiunge risorse, ambiente e provenienza.

Sezioni, tutte obbligatorie e senza chiavi in più salvo i campi facoltativi di OPZIONALI:
- `formato`, `nome` (minuscole, cifre, `.`, `_`, `-`), `scopo` (testo libero);
- `modello`: `encoder`; `pesi_sha256` di Violetto e dell'encoder; `vision_precision` (calcolo dell'encoder congelato);
  `prodotti_proiettori` (calcolo delle matrici dei proiettori); `projector_input_norm`, `vision_feature_block`,
  `rami_ausiliari`, `reiniezione`, `norma_rami` (architettura dell'adapter); `adapter_iniziale` con `percorso`, `sha256`
  di vl_adapter.safetensors e `origine`. Solo per il comando CPU `inizializza`, al loro posto si scrive `seme`
  (valida_preparazione). La ricetta risultante ha di nuovo i tre campi obbligatori;
- `corpus`: `percorso` della cartella preparata (scripts/f1_mix.py, scripts/f1_mm.py) e `manifest_sha256`, lo sha256
  del suo manifest.json. Il manifest originale resta il riferimento per gli sha256 dei file, la selezione e le immagini;
- `piano`: `seme`, `epoche`, `esempi_per_passo`, `esempi_per_riga`. Da questi e dalle scene del corpus si costruisce il
  piano di consumo (limite_vl.piano). Il seme inizializza anche torch prima della costruzione del modello, come nelle
  config storiche;
- `addestramento`: `contratto`, `risoluzione`, `coda` del collator, `loss`, `lr`, `warmup_passi`, `schedule`, `betas`,
  `eps`, `weight_decay` e `grad_clip` di AdamW, `ottimizzatore` (blocco di limite-vl-f1/2), `checkpoint_ogni_passi`;
  facoltativa `diagnostica_tensori_ogni_passi` (OPZIONALI), la cadenza delle statistiche per tensore di passi.jsonl:
  assente o 1 a ogni passo (il comportamento storico), 0 mai, N > 1 ai passi assoluti con (passo + 1) % N == 0;
  facoltativa `esempi_per_microbatch` (OPZIONALI), la capacità del microbatch del passo accumulato: `piano.esempi_per_passo`
  resta il batch effettivo, cioè gli esempi di un aggiornamento, e ogni lotto del piano si esegue in microbatch ordinati
  per lunghezza con gradienti pesati sui token supervisionati (pilota1_addestramento, B32A del collaudo 32264 con 32 e
  16). Deve essere minore di esempi_per_passo e suo divisore; assente, un solo forward e backward per passo (il
  percorso storico);
- `valutazione`: `insiemi` (percorso e sha256 del manifest degli insiemi del job 31880, obbligatori con i pacchetti
  `pilota-*`, altrimenti null), `valuta_ai_passi`, pacchetti `intermedie` e `finali`, `max_nuovi_token`,
  `generazione_batch`;
- `destinazione`: cartella del run, sotto `${OUTPUT_ROOT}/runs/`, separata dagli output storici.

**Percorsi.** Si scrivono rispetto alle radici di config/paths.env, per esempio `${DATA_ROOT}/f1/mm-1`; la stessa
ricetta vale su ogni macchina che le definisce. Non sono ammessi percorsi assoluti, radici sconosciute, `.` e `..`.

**Trainer.** `config_trainer` traduce la ricetta nella config piatta del trainer nel formato `limite-vl-f1/7`, con la
coda esplicita, che pilota1_addestramento.valida_config controlla: ciclo di training, ottimizzatori e controlli restano
quelli di scripts/pilota1_addestramento.py. `esempi_per_riga` ammette solo 1. La ricetta dichiara sempre
`addestramento.loss`. Nella config piatta la chiave `loss` compare solo per "supervised_chunked_ce", che applica
la testa alle sole posizioni supervisionate. La sua assenza identifica "chunked_ce" come nei run storici.
Un campo facoltativo passa alla config solo se la ricetta lo dichiara, senza default scritto: la config di
una ricetta senza il campo resta quella registrata nelle destinazioni esistenti, che quindi si riprendono, e una
ricetta che lo dichiara lo registra in ricetta.json e config.json. Dichiararlo, toglierlo o cambiarlo rende la ricetta
diversa, quindi non si riprende con l'altra forma.

**Precisione mista** (scheda §26, collaudo 32264). `vision_precision` "bf16" con `prodotti_proiettori` "bf16":
SigLIP2 congelato in BF16 e prodotti di fc1 e fc2 del proiettore principale e dei rami in bf16, con pesi master, bias,
accumulo e uscita dei prodotti in float32 (modeling.set_projector_matmul). `prodotti_proiettori` "fp32" è il valore
storico e non passa alla config, che per le ricette storiche resta quella registrata; "bf16" passa alla config come
`prodotti_proiettori`. pilota1_addestramento.valida_config ammette "bf16" solo con `vision_precision` "bf16" e
`generazione_batch` 1, la convenzione delle valutazioni scientifiche del run misto (encoder BF16, proiettori FP32,
batch 1).

**Destinazione.** Ogni segmento sotto `${OUTPUT_ROOT}/runs/` segue le regole del nome, quindi non comincia con un
punto: accanto alla destinazione `<nome>` stanno solo i file nascosti del run, `.<nome>.lock` e `.<nome>.registrazione`.
- *Un solo scrittore* (`esclusiva`): l'avvio ordinario prende l'esclusiva della destinazione prima di decidere fra
  creazione e ripresa e la tiene fino all'ultima scrittura. È un lock POSIX (fcntl) su `.<nome>.lock`, che il kernel
  rilascia quando il processo termina, anche per un kill o la fine del tempo del job: il job successivo può rilanciare
  subito. Un secondo processo che la trova presa si ferma (DestinazioneOccupata) prima di scrivere; il file riporta job,
  nodo e pid dell'ultimo proprietario. Sul cluster il lock passa dal filesystem condiviso (GlusterFS via FUSE).
- *Registrazione* (`registra_destinazione`): ricetta.json, config.json (la config del trainer), piano.tsv e piano.json si
  scrivono in `.<nome>.registrazione` e si pubblicano insieme rinominando la cartella nella destinazione. Un'interruzione
  prima del rename lascia la destinazione assente e una preparazione con i soli file della registrazione, che l'avvio
  successivo rimuove e rifà; dopo il rename la destinazione è completa e si riprende.
- *Ripresa* (`stato_destinazione`): una cartella esistente si riprende solo se contiene quei quattro file e ricetta,
  config e piano coincidono con quelli ricalcolati; altrimenti la ripresa è rifiutata.

Solo libreria standard."""
from __future__ import annotations

import contextlib
import copy
import errno
import fcntl
import json
import os
import re
import socket
from datetime import datetime
from pathlib import Path

from . import f1_dati
from . import piano as piani
from . import provenance

FORMATO = "limite-vl-ricetta/1"
FORMATO_TRAINER = "limite-vl-f1/7"  # pilota1_addestramento.FORMATO_F1_7
RADICI = ("PROJECT_ROOT", "DATA_ROOT", "OUTPUT_ROOT", "CHECKPOINT_ROOT")  # da config/paths.env
RADICE_RUN = "${OUTPUT_ROOT}/runs/"
LOSS_STORICA = "chunked_ce"
LOSS_SUPERVISIONATA = "supervised_chunked_ce"
LOSS = (LOSS_STORICA, LOSS_SUPERVISIONATA)
PRODOTTI_PROIETTORI = ("fp32", "bf16")  # VLModel.projector_matmul: "fp32" storico, "bf16" la precisione mista
PRODOTTI_STORICI = "fp32"  # non passa alla config del trainer (config_trainer)
FILE_DESTINAZIONE = ("ricetta.json", "config.json", "piano.tsv", "piano.json")

SCHEMA = {"formato": str, "nome": str, "scopo": str, "modello": dict, "corpus": dict, "piano": dict,
          "addestramento": dict, "valutazione": dict, "destinazione": str}
SEZIONI = {
    "modello": {"encoder": str, "pesi_sha256": dict, "vision_precision": str, "prodotti_proiettori": str,
                "projector_input_norm": str, "vision_feature_block": int, "rami_ausiliari": list, "reiniezione": str,
                "norma_rami": str, "adapter_iniziale": dict},
    "corpus": {"percorso": str, "manifest_sha256": str},
    "piano": {"seme": int, "epoche": int, "esempi_per_passo": int, "esempi_per_riga": int},
    "addestramento": {"contratto": str, "risoluzione": str, "coda": str, "loss": str, "lr": float,
                      "warmup_passi": int, "schedule": str, "betas": list, "eps": float, "weight_decay": float,
                      "grad_clip": float, "ottimizzatore": dict, "checkpoint_ogni_passi": int},
    "valutazione": {"insiemi": (dict, type(None)), "valuta_ai_passi": list, "intermedie": list, "finali": list,
                    "max_nuovi_token": int, "generazione_batch": int},
}
# Campi facoltativi per sezione, col loro tipo. Assenti, il trainer usa il valore storico (diagnostica a ogni passo).
OPZIONALI = {"modello":{"memoria":list, "scala_lettori":str, "variante":str,
                        "coordinate_chiavi":bool, "gate_dinamico":bool}, "addestramento": {"diagnostica_tensori_ogni_passi": int, "esempi_per_microbatch": int}}
ADAPTER = {"percorso": str, "sha256": str, "origine": str}
INSIEMI = {"percorso": str, "manifest_sha256": str}
_NOME = re.compile(r"[a-z0-9][a-z0-9._-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PERCORSO = re.compile(r"\$\{(" + "|".join(RADICI) + r")\}((?:/[^/\s]+)+)")


def _tipo_ok(valore, tipo) -> bool:
    if tipo is float:
        return isinstance(valore, (int, float)) and not isinstance(valore, bool)
    if tipo is int:
        return isinstance(valore, int) and not isinstance(valore, bool)
    return isinstance(valore, tipo)


def _controlla_chiavi(dove: str, obj, schema: dict, opzionali: dict | None = None) -> None:
    """Tutte le chiavi di schema, più quelle di opzionali presenti, nessun'altra; tipi di entrambe."""
    opzionali = opzionali or {}
    if not isinstance(obj, dict):
        raise ValueError(f"ricetta: {dove} non è un oggetto")
    missing, extra = sorted(set(schema) - set(obj)), sorted(set(obj) - set(schema) - set(opzionali))
    if missing or extra:
        raise ValueError(f"ricetta: in {dove} mancano {missing}, in più {extra}")
    tipi = {**schema, **{k: t for k, t in opzionali.items() if k in obj}}
    bad = [k for k, t in tipi.items() if not _tipo_ok(obj[k], t)]
    if bad:
        raise ValueError(f"ricetta: in {dove} tipo non ammesso per {bad}")


def _percorso_ok(valore: str) -> bool:
    m = _PERCORSO.fullmatch(valore)
    return bool(m) and not any(x in (".", "..") for x in m.group(2).split("/")[1:])


def microbatch_ammesso(esempi_per_passo: int, esempi_per_microbatch: int) -> bool:
    """Capacità del microbatch ammessa per il batch effettivo: intero >= 1, minore di esempi_per_passo e suo divisore
    (come pilota1_addestramento.microbatch_ammesso, che la ricontrolla sulla config del trainer)."""
    return (_tipo_ok(esempi_per_microbatch, int) and 1 <= esempi_per_microbatch < esempi_per_passo
            and esempi_per_passo % esempi_per_microbatch == 0)


def controlla_memoria(m):
    if {"variante","coordinate_chiavi","gate_dinamico"} & m.keys():
        from .memoria import opzioni
        opzioni(m)
    if "scala_lettori" in m:
        from .memoria import scala
        scala(m)
    if "memoria" not in m:
        return
    from .memoria import siti
    if (not siti(m["memoria"]) or m["encoder"]!="siglip2" or m["rami_ausiliari"]
            or m["reiniezione"]!="diretta" or m["vision_feature_block"]!=24
            or m["projector_input_norm"]!="layernorm-affine"):
        raise ValueError("configurazione Memoria incompatibile")


def valida_ricetta(ric: dict) -> dict:
    """Struttura, tipi, sha256, percorsi, destinazione e valori ammessi in questo intervento. Il resto (valori di
    ottimizzatore, architettura, pacchetti) lo controlla pilota1_addestramento.valida_config sulla config_trainer."""
    from . import calibrazione, architetture
    if isinstance(ric, dict) and ric.get("formato") == architetture.TECNICA:
        return architetture.valida_tecnica(ric)
    if isinstance(ric, dict) and ric.get("formato") == calibrazione.FASE:
        return calibrazione.valida(ric)
    return _valida(ric, preparazione=False)


def valida_preparazione(ric: dict) -> dict:
    """Stessa struttura, con il solo seme al posto dell'identità dell'adapter ancora da produrre."""
    return _valida(ric, preparazione=True)


def _valida(ric: dict, *, preparazione: bool) -> dict:
    _controlla_chiavi("radice", ric, SCHEMA)
    if ric["formato"] != FORMATO:
        raise ValueError(f"ricetta: formato {ric['formato']!r}, atteso {FORMATO!r}")
    for k, schema in SEZIONI.items():
        _controlla_chiavi(k, ric[k], schema, OPZIONALI.get(k))
    m, a, v = ric["modello"], ric["addestramento"], ric["valutazione"]
    controlla_memoria(m)
    adapter = m["adapter_iniziale"]
    _controlla_chiavi("modello.adapter_iniziale", adapter, {"seme": int} if preparazione else ADAPTER)
    if v["insiemi"] is not None:
        _controlla_chiavi("valutazione.insiemi", v["insiemi"], INSIEMI)
    checks = {
        "nome": bool(_NOME.fullmatch(ric["nome"])),
        "scopo": bool(ric["scopo"].strip()),
        "modello.pesi_sha256": (set(m["pesi_sha256"]) == {"violetto", m["encoder"]}
                                and all(isinstance(x, str) and _SHA256.fullmatch(x) for x in m["pesi_sha256"].values())),
        "modello.prodotti_proiettori": m["prodotti_proiettori"] in PRODOTTI_PROIETTORI,
        "corpus.manifest_sha256": bool(_SHA256.fullmatch(ric["corpus"]["manifest_sha256"])),
        "corpus.percorso": _percorso_ok(ric["corpus"]["percorso"]),
        "piano.seme": ric["piano"]["seme"] >= 0,
        "piano.esempi_per_riga": ric["piano"]["esempi_per_riga"] in piani.ESEMPI_PER_RIGA,
        "addestramento.loss": ric["addestramento"]["loss"] in LOSS,
        "addestramento.diagnostica_tensori_ogni_passi": a.get("diagnostica_tensori_ogni_passi", 1) >= 0,
        "addestramento.esempi_per_microbatch": ("esempi_per_microbatch" not in a or microbatch_ammesso(
            ric["piano"]["esempi_per_passo"], a["esempi_per_microbatch"])),
        "destinazione": (_percorso_ok(ric["destinazione"]) and ric["destinazione"].startswith(RADICE_RUN)
                         and all(_NOME.fullmatch(x) for x in ric["destinazione"][len(RADICE_RUN):].split("/"))),
    }
    if preparazione:
        # 100 * seme + costante per ramo ha periodo 2**30 sui 32 bit del generatore CPU.
        checks["modello.adapter_iniziale.seme"] = 0 <= adapter["seme"] < 2**30
    else:
        checks["modello.adapter_iniziale.sha256"] = bool(_SHA256.fullmatch(adapter["sha256"]))
        checks["modello.adapter_iniziale.percorso"] = _percorso_ok(adapter["percorso"])
    pilota = any(p in f1_dati.PACCHETTI_PILOTA for p in v["intermedie"] + v["finali"])
    checks["valutazione.insiemi"] = (v["insiemi"] is not None) == pilota
    if v["insiemi"] is not None:
        checks["valutazione.insiemi.manifest_sha256"] = bool(_SHA256.fullmatch(v["insiemi"]["manifest_sha256"]))
        checks["valutazione.insiemi.percorso"] = _percorso_ok(v["insiemi"]["percorso"])
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"ricetta: valori non ammessi per {bad}")
    return ric


def carica(path: Path) -> dict:
    return valida_ricetta(json.loads(Path(path).read_text(encoding="utf-8")))


def config_trainer(ric: dict) -> dict:
    """Config piatta del trainer (limite-vl-f1/7) equivalente alla ricetta, nell'ordine delle chiavi delle config
    registrate, con la coda, poi i prodotti dei proiettori e la loss se diversi dai valori storici, infine i campi
    facoltativi dichiarati. Un campo facoltativo assente nella ricetta manca anche nella config, come i valori storici:
    il confronto con config.json di una destinazione registrata prima di questi campi non cambia. Da validare con
    pilota1_addestramento.valida_config."""
    m, p, a, v = (copy.deepcopy(ric[k]) for k in ("modello", "piano", "addestramento", "valutazione"))
    prodotti = ({} if m["prodotti_proiettori"] == PRODOTTI_STORICI
                else {"prodotti_proiettori": m["prodotti_proiettori"]})
    loss = {} if a["loss"] == LOSS_STORICA else {"loss": a["loss"]}
    facoltativi = {k: a[k] for k in OPZIONALI["addestramento"] if k in a}
    tecnica = {}
    if "fase" in ric:
        valida_ricetta(ric)
        tecnica = dict(fase=ric["fase"], via=ric["via"], basi=a["basi"], salvataggi=a["salvataggi"])
        if "tratto" in ric:
            tecnica.update(tratto=ric["tratto"], cpu=ric["cpu"], dati=ric["corpus"]["manifest_sha256"],
                           modo_piano=p["modo"])
        if "numerica" in ric:
            tecnica["numerica"] = copy.deepcopy(ric["numerica"])
    return {**tecnica, "formato": FORMATO_TRAINER, "encoder": m["encoder"], "seme": p["seme"], "epoche": p["epoche"],
            "esempi_per_passo": p["esempi_per_passo"], "lr": a["lr"], "warmup_passi": a["warmup_passi"],
            "schedule": a["schedule"], "betas": a["betas"], "eps": a["eps"], "weight_decay": a["weight_decay"],
            "grad_clip": a["grad_clip"], "contratto": a["contratto"], "risoluzione": a["risoluzione"],
            "vision_precision": m["vision_precision"], "projector_input_norm": m["projector_input_norm"],
            "checkpoint_ogni_passi": a["checkpoint_ogni_passi"], "max_nuovi_token": v["max_nuovi_token"],
            "generazione_batch": v["generazione_batch"], "valuta_ai_passi": v["valuta_ai_passi"],
            "valutazioni_intermedie": v["intermedie"], "valutazioni_finali": v["finali"],
            "ottimizzatore": a["ottimizzatore"],
            "inizializzazione": {"adapter_sha256": m["adapter_iniziale"]["sha256"],
                                 "origine": m["adapter_iniziale"]["origine"]},
            "vision_feature_block": m["vision_feature_block"], "rami_ausiliari": m["rami_ausiliari"],
            "reiniezione": m["reiniezione"], "norma_rami": m["norma_rami"], "coda": a["coda"], **prodotti,
            **loss, **facoltativi, **{k:m[k] for k in OPZIONALI["modello"] if k in m}}


def risolvi(valore: str, env) -> Path:
    """`${RADICE}/a/b` -> <valore della radice nell'ambiente>/a/b; la radice deve essere un percorso assoluto."""
    m = _PERCORSO.fullmatch(valore)
    if not m or not _percorso_ok(valore):
        raise ValueError(f"percorso {valore!r}: atteso ${{RADICE}}/..., con RADICE fra {RADICI}, senza . e ..")
    root = env.get(m.group(1))
    if not root or not os.path.isabs(root):
        raise ValueError(f"{m.group(1)}={root!r}: radice non definita o non assoluta (caricare config/paths.env)")
    return Path(root).joinpath(*m.group(2).split("/")[1:])


def percorsi(ric: dict, env=None) -> dict:
    """Percorsi risolti della ricetta: adapter iniziale, corpus, insiemi (o None) e destinazione."""
    env = os.environ if env is None else env
    ins = ric["valutazione"]["insiemi"]
    return {"adapter_iniziale": risolvi(ric["modello"]["adapter_iniziale"]["percorso"], env),
            "corpus": risolvi(ric["corpus"]["percorso"], env),
            "insiemi": None if ins is None else risolvi(ins["percorso"], env),
            "destinazione": risolvi(ric["destinazione"], env)}


def differenze(a, b, prefisso: str = "") -> list[str]:
    """Campi diversi fra due valori JSON, come percorsi puntati (anche per tipo: 1 e 1.0 sono diversi)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{prefisso}.{k}" if prefisso else str(k)
            out += [p] if (k not in a or k not in b) else differenze(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, w) in enumerate(zip(a, b)) for x in differenze(u, w, f"{prefisso}[{i}]")]
    return [] if (type(a) is type(b) and a == b) else [prefisso or "."]


def controlla_pesi(ric: dict, pesi: list[dict]) -> dict:
    """sha256 dei pesi verificati dal trainer (pilota1_addestramento.pesi) uguali a modello.pesi_sha256."""
    got = {w["modello"]: w["sha256"] for w in pesi}
    want = ric["modello"]["pesi_sha256"]
    diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
    if diff or not all(w["ok"] for w in pesi):
        raise ValueError(f"pesi: sha256 diversi dalla ricetta per {diff} o non verificati ({pesi})")
    return {"uguali_alla_ricetta": True, "modelli": sorted(want)}


class DestinazioneOccupata(RuntimeError):
    """Un altro processo tiene l'esclusiva della destinazione: questo job non scrive nulla."""


_TENUTE: set[str] = set()  # esclusive tenute da questo processo: un lock POSIX non esclude il processo che lo tiene


def file_esclusiva(dest: Path) -> Path:
    dest = Path(dest)
    return dest.parent / f".{dest.name}.lock"


def cartella_registrazione(dest: Path) -> Path:
    dest = Path(dest)
    return dest.parent / f".{dest.name}.registrazione"


def _proprietario(fd: int) -> str:
    try:
        return os.pread(fd, 4096, 0).decode("utf-8", "replace").strip() or "proprietario non ancora scritto"
    except OSError as exc:
        return f"proprietario illeggibile ({exc})"


@contextlib.contextmanager
def esclusiva(dest: Path, job: str, **info):
    """Esclusiva della destinazione per la durata del blocco: lock POSIX esclusivo e non bloccante (fcntl.lockf) su
    `.<nome>.lock` accanto alla destinazione, creato se manca e mai cancellato (cancellarlo permetterebbe due lock su
    file diversi con lo stesso nome). Preso il lock, il file riporta job, nodo, pid, ora e `info`. DestinazioneOccupata
    se un altro processo, o questo stesso, la tiene già; un filesystem che non supporta i lock dà OSError: senza
    esclusiva non si scrive. Il lock si rilascia all'uscita dal blocco o alla terminazione del processo. Il file del
    lock non va aperto altrove nel processo: chiudere un altro descrittore dello stesso file rilascerebbe il lock."""
    path = file_esclusiva(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.path.realpath(path)
    if key in _TENUTE:
        raise DestinazioneOccupata(f"{dest}: esclusiva già tenuta da questo processo; nessuna scrittura")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise DestinazioneOccupata(f"{dest}: un altro processo scrive nella destinazione ({path}: "
                                           f"{_proprietario(fd)}); nessuna scrittura") from None
            raise
        owner = {"job_id": job, "nodo": socket.gethostname(), "pid": os.getpid(),
                 "dal": datetime.now().astimezone().isoformat(timespec="seconds"), **info}
        os.ftruncate(fd, 0)
        os.pwrite(fd, (json.dumps(owner, ensure_ascii=False) + "\n").encode("utf-8"), 0)
        os.fsync(fd)
        _TENUTE.add(key)
        try:
            yield {"file": str(path), **owner}
        finally:
            _TENUTE.discard(key)
    finally:
        os.close(fd)


def stato_destinazione(dest: Path, ric: dict, cfg: dict, pn: piani.Piano) -> dict:
    """Stato della destinazione senza scrivere: "nuova" se non esiste (con `registrazione_interrotta` se è rimasta la
    preparazione di un avvio interrotto prima della pubblicazione); "ripresa" se contiene FILE_DESTINAZIONE con
    ricetta, config del trainer e piano uguali a quelli ricalcolati e piano.tsv intatto. ValueError altrimenti."""
    dest = Path(dest)
    if not dest.exists():
        out = {"cartella": str(dest), "stato": "nuova"}
        if cartella_registrazione(dest).exists():
            out["registrazione_interrotta"] = str(cartella_registrazione(dest))
        return out
    if not dest.is_dir():
        raise ValueError(f"{dest}: esiste e non è una cartella")
    missing = [f for f in FILE_DESTINAZIONE if not (dest / f).is_file()]
    if missing:
        raise ValueError(f"{dest}: esiste ma mancano {missing}: non è la cartella di un run della ricetta; nessuna ripresa")
    checks = (("ricetta.json", ric, "ricetta diversa da quella"), ("config.json", cfg, "config del trainer diversa da quella"),
              ("piano.json", pn.identita(), "piano diverso da quello"))
    for name, want, what in checks:
        diff = differenze(json.loads((dest / name).read_text(encoding="utf-8")), want)
        if diff:
            raise ValueError(f"{dest}: {what} del run da riprendere in {diff[:8]}; nessuna ripresa")
    if provenance.sha256_file(dest / "piano.tsv") != pn.identita()["sha256_piano_tsv"]:
        raise ValueError(f"{dest}/piano.tsv: sha256 diverso dal piano registrato; nessuna ripresa")
    return {"cartella": str(dest), "stato": "ripresa"}


def _fsync_cartella(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:  # alcuni filesystem non sincronizzano le cartelle: il rename resta atomico
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise
    finally:
        os.close(fd)


def _scrivi(path: Path, testo: str) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(testo)
        fh.flush()
        os.fsync(fh.fileno())


def registra_destinazione(dest: Path, ric: dict, cfg: dict, pn: piani.Piano) -> dict:
    """Pubblica insieme ricetta.json, config.json, piano.tsv e piano.json nella destinazione, che non deve esistere: li
    scrive e sincronizza in `.<nome>.registrazione` e rinomina la cartella nella destinazione. Una preparazione rimasta da
    un avvio interrotto si rimuove prima, se contiene solo file della registrazione; con altri contenuti si rifiuta.
    Va chiamata con l'esclusiva della destinazione (`esclusiva`)."""
    dest = Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(f"{dest}: esiste già, nessuna nuova registrazione")
    stage = cartella_registrazione(dest)
    removed = []
    if os.path.lexists(stage):
        if not stage.is_dir() or stage.is_symlink():
            raise ValueError(f"{stage}: preparazione della registrazione che non è una cartella; non la tocco")
        found = sorted(p.name for p in stage.iterdir())
        foreign = [n for n in found if n not in FILE_DESTINAZIONE or not (stage / n).is_file()]
        if foreign:
            raise ValueError(f"{stage}: preparazione della registrazione con contenuti estranei {foreign}; non la rimuovo")
        for n in found:
            (stage / n).unlink()
        stage.rmdir()
        removed = found
    stage.mkdir(parents=True)
    files = {"ricetta.json": json.dumps(ric, indent=1, ensure_ascii=False) + "\n",
             "config.json": json.dumps(cfg, indent=1, ensure_ascii=False) + "\n",
             "piano.tsv": pn.tsv(),
             "piano.json": json.dumps(pn.identita(), indent=1, ensure_ascii=False) + "\n"}
    assert tuple(files) == FILE_DESTINAZIONE
    for name, text in files.items():
        _scrivi(stage / name, text)
    _fsync_cartella(stage)
    os.rename(stage, dest)
    _fsync_cartella(dest.parent)
    return {"cartella": str(dest), "file": list(FILE_DESTINAZIONE), "preparazione_interrotta_rimossa": removed}
