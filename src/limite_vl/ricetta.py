"""Ricetta di un run per l'ingresso unico del training: `sbatch slurm/train.sbatch config/runs/<run>.json`, formato
`limite-vl-ricetta/1`. Un solo JSON identifica tutto il run; Slurm aggiunge risorse, ambiente e provenienza.

Sezioni, tutte obbligatorie e senza chiavi in più:
- `formato`, `nome` (minuscole, cifre, `.`, `_`, `-`), `scopo` (testo libero);
- `modello`: `encoder`; `pesi_sha256` di Violetto e dell'encoder; `vision_precision` (calcolo dell'encoder congelato);
  `prodotti_proiettori` (calcolo delle matrici dei proiettori); `projector_input_norm`, `vision_feature_block`,
  `rami_ausiliari`, `reiniezione`, `norma_rami` (architettura dell'adapter); `adapter_iniziale` con `percorso`, `sha256`
  di vl_adapter.safetensors e `origine`;
- `corpus`: `percorso` della cartella preparata (scripts/f1_mix.py, scripts/f1_mm.py) e `manifest_sha256`, lo sha256
  del suo manifest.json. Il manifest originale resta il riferimento per gli sha256 dei file, la selezione e le immagini;
- `piano`: `seme`, `epoche`, `esempi_per_passo`, `esempi_per_riga`. Da questi e dalle scene del corpus si costruisce il
  piano di consumo (limite_vl.piano). Il seme inizializza anche torch prima della costruzione del modello, come nelle
  config storiche;
- `addestramento`: `contratto`, `risoluzione`, `coda` del collator, `loss`, `lr`, `warmup_passi`, `schedule`, `betas`,
  `eps`, `weight_decay` e `grad_clip` di AdamW, `ottimizzatore` (blocco di limite-vl-f1/2), `checkpoint_ogni_passi`;
- `valutazione`: `insiemi` (percorso e sha256 del manifest degli insiemi del job 31880, obbligatori con i pacchetti
  `pilota-*`, altrimenti null), `valuta_ai_passi`, pacchetti `intermedie` e `finali`, `max_nuovi_token`,
  `generazione_batch`;
- `destinazione`: cartella del run, sotto `${OUTPUT_ROOT}/runs/`, separata dagli output storici.

**Percorsi.** Si scrivono rispetto alle radici di config/paths.env, per esempio `${DATA_ROOT}/f1/mm-1`; la stessa
ricetta vale su ogni macchina che le definisce. Non sono ammessi percorsi assoluti, radici sconosciute, `.` e `..`.

**Trainer.** `config_trainer` traduce la ricetta nella config piatta del trainer nel formato `limite-vl-f1/7`, con la
coda esplicita, che pilota1_addestramento.valida_config controlla: ciclo di training, ottimizzatori e controlli restano
quelli di scripts/pilota1_addestramento.py. In questo intervento alcuni campi ammettono solo il valore storico:
`esempi_per_riga` 1, `loss` "chunked_ce" e `prodotti_proiettori` "fp32". Impacchettamento, loss sulle sole posizioni
supervisionate e precisione mista appartengono agli interventi successivi.

**Destinazione.** Un avvio nuovo registra ricetta.json, config.json (la config del trainer), piano.tsv e piano.json
(`registra_destinazione`). Una cartella esistente si riprende solo se contiene quei quattro file e ricetta, config e
piano coincidono con quelli ricalcolati (`stato_destinazione`); altrimenti la ripresa è rifiutata.

Solo libreria standard."""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

from . import f1_dati
from . import piano as piani
from . import provenance

FORMATO = "limite-vl-ricetta/1"
FORMATO_TRAINER = "limite-vl-f1/7"  # pilota1_addestramento.FORMATO_F1_7
RADICI = ("PROJECT_ROOT", "DATA_ROOT", "OUTPUT_ROOT", "CHECKPOINT_ROOT")  # da config/paths.env
RADICE_RUN = "${OUTPUT_ROOT}/runs/"
LOSS = ("chunked_ce",)  # testa di Violetto su tutte le posizioni (modeling.chunked_ce), la loss storica
PRODOTTI_PROIETTORI = ("fp32",)  # VLModel.projector_matmul storico (set_projector_matmul non chiamato)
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


def _controlla_chiavi(dove: str, obj, schema: dict) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"ricetta: {dove} non è un oggetto")
    missing, extra = sorted(set(schema) - set(obj)), sorted(set(obj) - set(schema))
    if missing or extra:
        raise ValueError(f"ricetta: in {dove} mancano {missing}, in più {extra}")
    bad = [k for k, t in schema.items() if not _tipo_ok(obj[k], t)]
    if bad:
        raise ValueError(f"ricetta: in {dove} tipo non ammesso per {bad}")


def _percorso_ok(valore: str) -> bool:
    m = _PERCORSO.fullmatch(valore)
    return bool(m) and not any(x in (".", "..") for x in m.group(2).split("/")[1:])


def valida_ricetta(ric: dict) -> dict:
    """Struttura, tipi, sha256, percorsi, destinazione e valori ammessi in questo intervento. Il resto (valori di
    ottimizzatore, architettura, pacchetti) lo controlla pilota1_addestramento.valida_config sulla config_trainer."""
    _controlla_chiavi("radice", ric, SCHEMA)
    if ric["formato"] != FORMATO:
        raise ValueError(f"ricetta: formato {ric['formato']!r}, atteso {FORMATO!r}")
    for k, schema in SEZIONI.items():
        _controlla_chiavi(k, ric[k], schema)
    m, v = ric["modello"], ric["valutazione"]
    _controlla_chiavi("modello.adapter_iniziale", m["adapter_iniziale"], ADAPTER)
    if v["insiemi"] is not None:
        _controlla_chiavi("valutazione.insiemi", v["insiemi"], INSIEMI)
    checks = {
        "nome": bool(_NOME.fullmatch(ric["nome"])),
        "scopo": bool(ric["scopo"].strip()),
        "modello.pesi_sha256": (set(m["pesi_sha256"]) == {"violetto", m["encoder"]}
                                and all(isinstance(x, str) and _SHA256.fullmatch(x) for x in m["pesi_sha256"].values())),
        "modello.prodotti_proiettori": m["prodotti_proiettori"] in PRODOTTI_PROIETTORI,
        "modello.adapter_iniziale.sha256": bool(_SHA256.fullmatch(m["adapter_iniziale"]["sha256"])),
        "modello.adapter_iniziale.percorso": _percorso_ok(m["adapter_iniziale"]["percorso"]),
        "corpus.manifest_sha256": bool(_SHA256.fullmatch(ric["corpus"]["manifest_sha256"])),
        "corpus.percorso": _percorso_ok(ric["corpus"]["percorso"]),
        "piano.seme": ric["piano"]["seme"] >= 0,
        "piano.esempi_per_riga": ric["piano"]["esempi_per_riga"] in piani.ESEMPI_PER_RIGA,
        "addestramento.loss": ric["addestramento"]["loss"] in LOSS,
        "destinazione": (_percorso_ok(ric["destinazione"]) and ric["destinazione"].startswith(RADICE_RUN)
                         and len(ric["destinazione"]) > len(RADICE_RUN)),
    }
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
    registrate e con la coda in fondo. Da validare con pilota1_addestramento.valida_config."""
    m, p, a, v = (copy.deepcopy(ric[k]) for k in ("modello", "piano", "addestramento", "valutazione"))
    return {"formato": FORMATO_TRAINER, "encoder": m["encoder"], "seme": p["seme"], "epoche": p["epoche"],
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
            "reiniezione": m["reiniezione"], "norma_rami": m["norma_rami"], "coda": a["coda"]}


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


def controlla_manifest(cartella: Path, atteso: str, dove: str) -> str:
    """sha256 di <cartella>/manifest.json uguale a quello della ricetta, prima di leggerne il contenuto."""
    got = provenance.sha256_file(Path(cartella) / "manifest.json")
    if got != atteso:
        raise ValueError(f"{cartella}/manifest.json: sha256 {got[:16]} diverso da {dove} della ricetta ({atteso[:16]})")
    return got


def stato_destinazione(dest: Path, ric: dict, cfg: dict, pn: piani.Piano) -> dict:
    """Stato della destinazione senza scrivere: "nuova" se non esiste; "ripresa" se contiene FILE_DESTINAZIONE con
    ricetta, config del trainer e piano uguali a quelli ricalcolati e piano.tsv intatto. ValueError altrimenti."""
    dest = Path(dest)
    if not dest.exists():
        return {"cartella": str(dest), "stato": "nuova"}
    if not dest.is_dir():
        raise ValueError(f"{dest}: esiste e non è una cartella")
    missing = [f for f in FILE_DESTINAZIONE if not (dest / f).is_file()]
    if missing:
        raise ValueError(f"{dest}: esiste ma mancano {missing}: non è la cartella di un run della ricetta o la "
                         "registrazione è incompleta; nessuna ripresa")
    checks = (("ricetta.json", ric, "ricetta diversa da quella"), ("config.json", cfg, "config del trainer diversa da quella"),
              ("piano.json", pn.identita(), "piano diverso da quello"))
    for name, want, what in checks:
        diff = differenze(json.loads((dest / name).read_text(encoding="utf-8")), want)
        if diff:
            raise ValueError(f"{dest}: {what} del run da riprendere in {diff[:8]}; nessuna ripresa")
    if provenance.sha256_file(dest / "piano.tsv") != pn.identita()["sha256_piano_tsv"]:
        raise ValueError(f"{dest}/piano.tsv: sha256 diverso dal piano registrato; nessuna ripresa")
    return {"cartella": str(dest), "stato": "ripresa"}


def registra_destinazione(dest: Path, ric: dict, cfg: dict, pn: piani.Piano) -> dict:
    """Cartella nuova del run con ricetta.json, config.json, piano.tsv e piano.json; errore se esiste già."""
    dest = Path(dest)
    dest.mkdir(parents=True)
    provenance.write_new_json(dest / "ricetta.json", ric)
    provenance.write_new_json(dest / "config.json", cfg)
    tmp = dest / "piano.tsv.tmp"
    tmp.write_text(pn.tsv(), encoding="utf-8")
    provenance.refuse_existing(dest / "piano.tsv")
    os.replace(tmp, dest / "piano.tsv")
    provenance.write_new_json(dest / "piano.json", pn.identita())
    return {"cartella": str(dest), "file": list(FILE_DESTINAZIONE)}
