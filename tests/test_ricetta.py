#!/usr/bin/env python3
"""Test CPU dell'ingresso unico del training (limite_vl.ricetta, limite_vl.piano e il sottocomando `ricetta` di
scripts/pilota1_addestramento.py). Controlla:
- ricetta di riferimento (config/runs/c3-mm1-riferimento-32194.json): valida; config del trainer uguale a quella
  registrata del run 32194 salvo formato (limite-vl-f1/7) e coda esplicita (la storica del 32194), con le chiavi nello
  stesso ordine; adapter iniziale e corpus del 32194; percorsi uguali a quelli del lancio storico (comando nel manifest
  del 32194, se la copia c'è) e destinazione nuova sotto ${OUTPUT_ROOT}/runs/;
- validazione: chiavi mancanti o in più, tipi, sha256, percorsi (assoluti, radici sconosciute, ..), destinazione fuori
  da runs/, valori non ancora supportati (esempi per riga, loss, prodotti dei proiettori), insiemi e pacchetti del
  pilota, valori del trainer (coda, rami, NorMuon); risoluzione dei percorsi con le radici;
- piano (esito noto): flusso e lotti di pilota1_dati.ordine e lotti, identità, piano.tsv nel formato di consumati.tsv,
  batch diverso con lo stesso flusso, confronto col flusso della preparazione e coi consumati; sugli ID di consumati.tsv
  del run 32194 (copia sul Mac, se c'è) le coppie (passo, ID) uguali a batch 16 e la stessa sequenza a batch 8;
- piano passato ad addestra: parametri della config e scene note, altrimenti rifiutato;
- destinazione: nuova, registrata, ripresa compatibile; rifiutate ricetta e piano diversi, piano.tsv alterato,
  cartella estranea o incompleta;
- ingresso ordinario fino ad addestra con il collaudo ridotto dei modelli piccoli veri (Violetto e SigLIP2 di
  tests/test_f1_architetture.py, architettura C3) su un corpus mm-1 finto: verifica CPU senza modello, senza CUDA e
  senza scritture nella destinazione; avvio che passa ad addestra la config validata e il piano registrato, con
  consumati.tsv identico a piano.tsv; nuovo avvio di un run completo; batch cambiato nella sola ricetta (stessa
  destinazione rifiutata, destinazione nuova accettata), con interruzione e ripresa; ripresa rifiutata con una ricetta
  diversa; digest del corpus errato rifiutato in verifica e nell'avvio; main() con --verifica e senza CUDA.
Importa torch e transformers: sul portatile o in un job CPU (slurm/tests_cpu.sbatch tests/test_ricetta.py)."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import piano as piani  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402

FAILS: list[str] = []
RIFERIMENTO = ROOT / "config/runs/c3-mm1-riferimento-32194.json"
STORICA = ROOT / "config/runs/f1-architetture-3-C.json"
# Copie sul Mac dei rapporti del run 32194 e della preparazione di mm-1 (assenti sul cluster: i controlli si saltano).
RAPPORTI = ROOT.parent / "rapporti"
RUN_32194 = RAPPORTI / "f1-architetture-3-run-32191-32197/run/C"
MANIFEST_MM1 = RAPPORTI / "f1-mm-32093/preparazione/manifest.json"
ATTESO = {"manifest_mm1": "4f3de5861898a85136b2d2b5fbacb409e7216a26f4f5d243fd5fd69f9b47e750",
          "adapter": "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e",
          "sha256_flusso": "19c2d850c6a09e1b01728962ca4e8b1faa2a201430fd3f5c04c3b39968df4ea6",
          "consumati_tsv": "026d2edafacd436dd94c5540059f18ba1d61923a34a75f0bf6b7de0fc05c3476"}
SILENZIO = (lambda s: None)


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception, testo: str | None = None) -> bool:
    try:
        fn()
    except exc as e:
        return testo is None or testo in str(e)
    return False


def senza(d: dict, *chiavi) -> dict:
    return {k: v for k, v in d.items() if k not in chiavi}


def riferimento() -> dict:
    return ricette.carica(RIFERIMENTO)


def con(ric: dict, **campi) -> dict:
    """Copia della ricetta con i campi dati, per percorso puntato (es. piano.esempi_per_passo=8)."""
    out = copy.deepcopy(ric)
    for chiave, valore in campi.items():
        *testa, ultima = chiave.split("__")
        d = out
        for k in testa:
            d = d[k]
        if valore is KeyError:
            del d[ultima]
        else:
            d[ultima] = valore
    return out


def rifiutata(ric: dict) -> bool:
    try:
        trainer.valida_config(ricette.config_trainer(ricette.valida_ricetta(ric)))
    except ValueError:
        return True
    return False


# ---------------------------------------------------------------- ricetta di riferimento

def test_riferimento():
    ric = riferimento()
    cfg = trainer.valida_config(ricette.config_trainer(ric))
    st = json.loads(STORICA.read_text(encoding="utf-8"))
    check("riferimento: config del trainer uguale alla config del 32194 salvo formato e coda, chiavi nello stesso ordine",
          not ricette.differenze(senza(cfg, "formato", "coda"), senza(st, "formato")) and list(cfg) == list(st) + ["coda"],
          ricette.differenze(senza(cfg, "formato", "coda"), senza(st, "formato")))
    check("riferimento: formato limite-vl-f1/7 con la coda storica, la stessa del 32194",
          cfg["formato"] == trainer.FORMATO_F1_7 == ricette.FORMATO_TRAINER
          and cfg["coda"] == trainer.CODA_STORICA == trainer.coda_del_collator(st))
    check("riferimento: seme 0, un'epoca, batch 16, un esempio per riga, chunked_ce, encoder e prodotti dei proiettori fp32",
          ric["piano"] == {"seme": 0, "epoche": 1, "esempi_per_passo": 16, "esempi_per_riga": 1}
          and ric["addestramento"]["loss"] == "chunked_ce" and ric["modello"]["vision_precision"] == "fp32"
          and ric["modello"]["prodotti_proiettori"] == "fp32")
    check("riferimento: adapter iniziale e manifest del corpus del 32194",
          ric["modello"]["adapter_iniziale"]["sha256"] == ATTESO["adapter"] == st["inizializzazione"]["adapter_sha256"]
          and ric["corpus"]["manifest_sha256"] == ATTESO["manifest_mm1"])
    radici = {"DATA_ROOT": "/home/lebone/vision_limite/data", "OUTPUT_ROOT": "/home/lebone/vision_limite/outputs"}
    p = ricette.percorsi(ric, radici)
    check("riferimento: destinazione nuova sotto outputs/runs, distinta dalla cartella del 32194",
          p["destinazione"] == Path("/home/lebone/vision_limite/outputs/runs/c3-mm1-riferimento-32194")
          and p["destinazione"] != Path("/home/lebone/vision_limite/outputs/f1-architetture-3/run/C"))
    manifest = RUN_32194 / "manifest-32194.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        cmd = m["comando"]
        arg = {k: Path(cmd[cmd.index(k) + 1]) for k in ("--dati", "--insiemi", "--parti-da")}
        check("riferimento: corpus, insiemi e adapter iniziale del comando del 32194 (manifest-32194.json)",
              (p["corpus"], p["insiemi"], p["adapter_iniziale"]) == (arg["--dati"], arg["--insiemi"], arg["--parti-da"])
              and m["dati_f1"]["manifest_sha256"] == ric["corpus"]["manifest_sha256"]
              and m["insiemi"]["manifest_sha256"] == ric["valutazione"]["insiemi"]["manifest_sha256"]
              and {w["modello"]: w["sha256"] for w in m["pesi"]} == ric["modello"]["pesi_sha256"]
              and not ricette.differenze(m["config"], st), arg)
    else:
        print("salto il confronto col manifest del 32194: copia assente")
    if MANIFEST_MM1.is_file():
        check("riferimento: manifest di mm-1 (copia del job 32093) con lo sha256 della ricetta",
              provenance.sha256_file(MANIFEST_MM1) == ric["corpus"]["manifest_sha256"])
    else:
        print("salto il manifest di mm-1: copia assente")


def test_validazione():
    ric = riferimento()
    check("validazione: ricetta di riferimento accettata", not rifiutata(ric))
    b8 = con(ric, piano__esempi_per_passo=8)
    cfg8, cfg16 = (trainer.valida_config(ricette.config_trainer(r)) for r in (b8, ric))
    check("validazione: batch 8 nella sola ricetta accettato, config diversa solo in esempi_per_passo",
          not rifiutata(b8) and ricette.differenze(b8, ric) == ["piano.esempi_per_passo"]
          and ricette.differenze(cfg8, cfg16) == ["esempi_per_passo"])
    check("validazione: seme 1 nella sola ricetta accettato, config diversa solo in seme",
          not rifiutata(con(ric, piano__seme=1))
          and ricette.differenze(ricette.config_trainer(con(ric, piano__seme=1)), cfg16) == ["seme"])
    senza_pilota = con(ric, valutazione__intermedie=["mm-sviluppo"], valutazione__finali=["mm-sviluppo"])
    check("validazione: senza pacchetti del pilota gli insiemi sono null",
          rifiutata(senza_pilota) and not rifiutata(con(senza_pilota, valutazione__insiemi=None)))
    casi = {
        "formato": con(ric, formato="limite-vl-ricetta/2"),
        "sezione mancante": con(ric, piano=KeyError),
        "chiave in più": con(ric, extra=1),
        "chiave in più nel piano": con(ric, piano__batch=16),
        "seme stringa": con(ric, piano__seme="0"),
        "seme booleano": con(ric, piano__seme=True),
        "seme negativo": con(ric, piano__seme=-1),
        "esempi per passo zero": con(ric, piano__esempi_per_passo=0),
        "epoche zero": con(ric, piano__epoche=0),
        "due esempi per riga": con(ric, piano__esempi_per_riga=2),
        "loss non supportata": con(ric, addestramento__loss="supervised_chunked_ce"),
        "prodotti bf16 non supportati": con(ric, modello__prodotti_proiettori="bf16"),
        "coda sconosciuta": con(ric, addestramento__coda="Nuova"),
        "nome con maiuscole": con(ric, nome="C3 riferimento"),
        "scopo vuoto": con(ric, scopo=" "),
        "sha256 dell'adapter corto": con(ric, modello__adapter_iniziale__sha256="3fe9"),
        "sha256 del manifest in maiuscolo": con(ric, corpus__manifest_sha256=ATTESO["manifest_mm1"].upper()),
        "pesi senza l'encoder": con(ric, modello__pesi_sha256={"violetto": "a" * 64}),
        "percorso assoluto": con(ric, corpus__percorso="/home/lebone/vision_limite/data/f1/mm-1"),
        "radice sconosciuta": con(ric, corpus__percorso="${HOME}/f1/mm-1"),
        "percorso con ..": con(ric, corpus__percorso="${DATA_ROOT}/../f1/mm-1"),
        "destinazione fuori da runs": con(ric, destinazione="${OUTPUT_ROOT}/f1-architetture-3/run/C"),
        "destinazione runs vuota": con(ric, destinazione="${OUTPUT_ROOT}/runs/"),
        "insiemi null coi pacchetti del pilota": con(ric, valutazione__insiemi=None),
        "pacchetto sconosciuto": con(ric, valutazione__finali=["boh"]),
        "ramo fuori dall'encoder": con(ric, modello__rami_ausiliari=[{"blocco_vit": 30, "inserimento": 0}]),
        "NorMuon senza una matrice": con(ric, addestramento__ottimizzatore__normuon__tensori=[
            "projector.fc1.weight", "projector.fc2.weight"]),
        "lr stringa": con(ric, addestramento__lr="0.001"),
    }
    accettati = [k for k, r in casi.items() if not rifiutata(r)]
    check(f"validazione: {len(casi)} ricette non valide rifiutate", not accettati, accettati)
    env = {"DATA_ROOT": "/r/data", "OUTPUT_ROOT": "/r/outputs"}
    check("percorsi: radici di config/paths.env, radice assente o relativa rifiutata",
          ricette.risolvi("${DATA_ROOT}/f1/mm-1", env) == Path("/r/data/f1/mm-1")
          and raises(lambda: ricette.risolvi("${CHECKPOINT_ROOT}/x", env), ValueError, "CHECKPOINT_ROOT")
          and raises(lambda: ricette.risolvi("${DATA_ROOT}/x", {"DATA_ROOT": "data"}), ValueError)
          and raises(lambda: ricette.risolvi("${DATA_ROOT}/./x", env), ValueError))


# ---------------------------------------------------------------- piano

def test_piano(tmp: Path):
    scenes = [{"scena": f"s{i:03d}"} for i in range(50)]
    pn = piani.costruisci(scenes, 0, 2, 16)
    pn8 = piani.costruisci(scenes, 0, 2, 8)
    ident, ident8 = pn.identita(), pn8.identita()
    check("piano: flusso e lotti di pilota1_dati.ordine e lotti",
          pn.flusso() == dati.ordine(scenes, 0, 2) and [list(b) for b in pn.lotti] == dati.lotti(dati.ordine(scenes, 0, 2), 16))
    check("piano: identità (7 passi, ultimo da 4, 100 esposizioni di 50 scene)",
          (ident["passi"], ident["ultimo_lotto"], ident["esposizioni"], ident["scene_distinte"]) == (7, 4, 100, 50), ident)
    check("piano: batch 8 con lo stesso flusso e un piano.tsv diverso (13 passi, ultimo da 4)",
          ident8["sha256_flusso"] == ident["sha256_flusso"] and ident8["sha256_piano_tsv"] != ident["sha256_piano_tsv"]
          and (ident8["passi"], ident8["ultimo_lotto"]) == (13, 4) and pn8.flusso() == pn.flusso())
    check("piano: sha256_flusso uguale a f1_dati.flusso_sha256 della preparazione",
          ident["sha256_flusso"] == __import__("limite_vl.f1_dati", fromlist=["x"]).flusso_sha256(scenes, 0, 2))
    tsv = tmp / "piano.tsv"
    tsv.write_text(pn.tsv(), encoding="utf-8")
    check("piano: piano.tsv nel formato di consumati.tsv, riletto uguale",
          pn.tsv().startswith("passo\tscena\n0\t") and piani.leggi_tsv(tsv) == pn.coppie()
          and trainer.leggi_consumati(tsv, 10 ** 9) == pn.coppie())
    check("piano: immutabile", isinstance(pn.lotti, tuple) and all(isinstance(b, tuple) for b in pn.lotti)
          and raises(lambda: setattr(pn, "lotti", ()), dataclasses.FrozenInstanceError))
    check("piano: parametri non validi e scene ripetute o assenti rifiutati",
          all(raises(f, ValueError) for f in (
              lambda: piani.costruisci(scenes, 0, 1, 16, esempi_per_riga=2), lambda: piani.costruisci(scenes, 0, 0, 16),
              lambda: piani.costruisci(scenes, 0, 1, True), lambda: piani.costruisci(scenes, -1, 1, 16),
              lambda: piani.costruisci(scenes + scenes[:1], 0, 1, 16), lambda: piani.costruisci([], 0, 1, 16))))
    reg = {"seme": 0, "epoche": 2, "esempi_per_passo": 16, "sha256_flusso": ident["sha256_flusso"]}
    c16, c8 = piani.confronta_preparazione(reg, pn), piani.confronta_preparazione(reg, pn8)
    check("piano: stesso seme ed epoche della preparazione, stesso flusso con qualunque batch",
          c16["confrontabile"] and c16["stessi_esempi_per_passo"] and c8["confrontabile"] and c8["stesso_flusso"]
          and not c8["stessi_esempi_per_passo"])
    check("piano: flusso diverso da quello della preparazione rifiutato; altro seme o nessun ordine non confrontabili",
          raises(lambda: piani.confronta_preparazione({**reg, "sha256_flusso": "0" * 64}, pn), ValueError)
          and not piani.confronta_preparazione({**reg, "seme": 1}, pn)["confrontabile"]
          and not piani.confronta_preparazione(None, pn)["confrontabile"])
    a, b = piani.confronta_consumati(pn, tsv), piani.confronta_consumati(pn8, tsv)
    corto = tmp / "corto.tsv"
    corto.write_text("".join(pn.tsv().splitlines(True)[:-1]), encoding="utf-8")
    c = piani.confronta_consumati(pn, corto)
    check("piano: confronto coi consumati, coppia per coppia",
          a["coppie_uguali"] and a["file_uguale_al_piano_tsv"] and a["lotti"] == 7 and a["ultimo_lotto"] == 4
          and b["sequenza_uguale"] and not b["coppie_uguali"] and b["prima_coppia_diversa"]["indice"] == 8
          and not c["coppie_uguali"] and c["prima_coppia_diversa"]["indice"] == 99, (b["prima_coppia_diversa"], c["prima_coppia_diversa"]))
    cons = RUN_32194 / "consumati.tsv"
    if not cons.is_file():
        print("salto gli ID del 32194: consumati.tsv assente")
        return
    ids = [s for _, s in piani.leggi_tsv(cons)]
    reali = [{"scena": s} for s in ids]
    r16 = piani.costruisci(reali, 0, 1, 16)
    r8 = piani.costruisci(reali, 0, 1, 8)
    k16, k8 = piani.confronta_consumati(r16, cons), piani.confronta_consumati(r8, cons)
    i16, i8 = r16.identita(), r8.identita()
    check("piano sugli ID del 32194, batch 16: ogni coppia (passo, ID) uguale a consumati.tsv, 57.676 esposizioni, "
          "3.605 lotti, ultimo da 12, file identico",
          k16["coppie_uguali"] and k16["file_uguale_al_piano_tsv"] and k16["sha256"] == ATTESO["consumati_tsv"]
          and (i16["esposizioni"], i16["passi"], i16["ultimo_lotto"]) == (57676, 3605, 12)
          and i16["sha256_flusso"] == ATTESO["sha256_flusso"], {k: i16[k] for k in ("passi", "ultimo_lotto")})
    check("piano sugli ID del 32194, batch 8: stessi ID nello stesso ordine, 7.210 lotti, ultimo da 4",
          k8["sequenza_uguale"] and not k8["coppie_uguali"] and i8["sha256_flusso"] == ATTESO["sha256_flusso"]
          and (i8["passi"], i8["ultimo_lotto"]) == (7210, 4), {k: i8[k] for k in ("passi", "ultimo_lotto")})


def test_piano_in_addestra():
    scenes = [{"scena": f"s{i:03d}"} for i in range(20)]
    cfg = {"seme": 0, "epoche": 1, "esempi_per_passo": 16}
    pn = piani.costruisci(scenes, 0, 1, 16)
    trainer.controlla_piano(pn, cfg, scenes)
    check("addestra: piano con altri parametri, scene estranee o di un altro tipo rifiutato",
          raises(lambda: trainer.controlla_piano(piani.costruisci(scenes, 0, 1, 8), cfg, scenes), ValueError)
          and raises(lambda: trainer.controlla_piano(piani.costruisci(scenes, 1, 1, 16), cfg, scenes), ValueError)
          and raises(lambda: trainer.controlla_piano(pn, cfg, scenes[1:]), ValueError)
          and raises(lambda: trainer.controlla_piano([list(b) for b in pn.lotti], cfg, scenes), TypeError))


# ---------------------------------------------------------------- destinazione

def test_destinazione(tmp: Path):
    ric = riferimento()
    cfg = trainer.valida_config(ricette.config_trainer(ric))
    scenes = [{"scena": f"s{i:03d}"} for i in range(40)]
    pn = piani.costruisci(scenes, 0, 1, 16)
    dest = tmp / "outputs/runs/prova"
    check("destinazione: assente = nuova", ricette.stato_destinazione(dest, ric, cfg, pn)["stato"] == "nuova")
    ricette.registra_destinazione(dest, ric, cfg, pn)
    check("destinazione: registrati ricetta, config, piano.tsv e piano.json",
          sorted(p.name for p in dest.iterdir()) == sorted(ricette.FILE_DESTINAZIONE)
          and (dest / "piano.tsv").read_text(encoding="utf-8") == pn.tsv()
          and json.loads((dest / "piano.json").read_text()) == pn.identita()
          and not ricette.differenze(json.loads((dest / "config.json").read_text()), cfg))
    check("destinazione: nessuna seconda registrazione", raises(lambda: ricette.registra_destinazione(dest, ric, cfg, pn),
                                                                FileExistsError))
    check("destinazione: ripresa con ricetta, config e piano uguali",
          ricette.stato_destinazione(dest, ric, cfg, pn)["stato"] == "ripresa")
    lr = con(ric, addestramento__lr=0.002)
    b8 = con(ric, piano__esempi_per_passo=8)
    check("destinazione: ripresa rifiutata con un'altra ricetta (lr, batch)",
          raises(lambda: ricette.stato_destinazione(dest, lr, ricette.config_trainer(lr), pn), ValueError, "addestramento.lr")
          and raises(lambda: ricette.stato_destinazione(dest, b8, ricette.config_trainer(b8), piani.costruisci(scenes, 0, 1, 8)),
                     ValueError, "piano.esempi_per_passo"))
    check("destinazione: ripresa rifiutata con un piano diverso (una scena in meno)",
          raises(lambda: ricette.stato_destinazione(dest, ric, cfg, piani.costruisci(scenes[1:], 0, 1, 16)), ValueError,
                 "piano diverso"))
    with open(dest / "piano.tsv", "a", encoding="utf-8") as fh:
        fh.write("99\tsXXX\n")
    check("destinazione: piano.tsv alterato rifiutato",
          raises(lambda: ricette.stato_destinazione(dest, ric, cfg, pn), ValueError, "piano.tsv"))
    estranea = tmp / "outputs/runs/estranea"
    estranea.mkdir(parents=True)
    (estranea / "config.json").write_text(json.dumps(cfg))
    file_ = tmp / "outputs/runs/file"
    file_.write_text("x")
    check("destinazione: cartella estranea o incompleta, o un file, rifiutati",
          raises(lambda: ricette.stato_destinazione(estranea, ric, cfg, pn), ValueError, "mancano")
          and raises(lambda: ricette.stato_destinazione(file_, ric, cfg, pn), ValueError))


# ---------------------------------------------------------------- ingresso ordinario con il collaudo ridotto

def neutre_finte(sets: Path) -> None:
    """ingressi_neutri.jsonl e neutre.tar dello sviluppo degli insiemi finti (stessi ID, immagini bianche), registrati
    nel manifest come nel job 31880: l'ingresso li verifica coi pacchetti del pilota (PILOTA_VALUTAZIONE)."""
    sub = sets / "valutazione/sviluppo"
    rows = dati.ingressi_valutazione(sub / "ingressi.jsonl")
    (sub / "ingressi_neutri.jsonl").write_text("".join(json.dumps({**r, "immagine": r["immagine"].replace(
        "immagini/", "neutre/")}) + "\n" for r in rows))
    from PIL import Image
    import io

    with tarfile.open(sub / "neutre.tar", "w") as tar:
        for r in rows:
            buf = io.BytesIO()
            Image.new("RGB", (96, 64), "white").save(buf, format="PNG")
            tpa.tar_add(tar, r["immagine"].replace("immagini/", "neutre/"), buf.getvalue())
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f"valutazione/sviluppo/{n}", "sha256": provenance.sha256_file(sub / n)}
                         for n in ("ingressi_neutri.jsonl", "neutre.tar")]
    (sets / "manifest.json").write_text(json.dumps(manifest))


def scrivi(path: Path, ric: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ric, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_ingresso(tmp: Path):
    lm0, vision0 = TA.componenti()
    costruiti: list = []

    def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
        lm, vision = TA.decoder_nuovo(), copy.deepcopy(vision0)
        torch.manual_seed(cfg["seme"])
        model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
        trainer.controlla_modello(cfg, model)
        if adapter is not None:
            model.load_adapter(str(adapter), check_block=controlla_blocco)
        costruiti.append(model)
        return model, TA.ProcessoreFinto(model.patch_order), {"finto": True}

    def pesi_finti(cfg):
        return [{"modello": m, "sha256": c * 64, "blob": c * 64, "fissato": None, "ok": True}
                for m, c in (("violetto", "a"), (cfg["encoder"], "b"))]

    chiamate: list[dict] = []
    interrompi: dict = {}
    originali = {k: getattr(trainer, k) for k in ("modello_reale", "pesi", "addestra")}

    def addestra_registrato(model, processor, scenes, pngs, cfg, run, device, **kw):
        chiamate.append({"cfg": copy.deepcopy(cfg), "piano": kw.get("piano"), "riprendi": kw.get("riprendi"), "run": run})
        if "al_passo" in interrompi:
            def stop(step, k=interrompi.pop("al_passo")):
                if step == k:
                    raise trainer.InterruzioneSimulata(f"dopo il passo {step}")
            kw["dopo_passo"] = stop
        return originali["addestra"](model, processor, scenes, pngs, cfg, run, device, **kw)

    data_root, out_root = tmp / "data", tmp / "outputs"
    scenes, pngs = TA.scene_finte(50)
    corpus, sets = TA.mm_finto(data_root, scenes, pngs)
    neutre_finte(sets)
    env = {"DATA_ROOT": str(data_root), "OUTPUT_ROOT": str(out_root)}
    ric = con(riferimento(), modello__pesi_sha256={"violetto": "a" * 64, "siglip2": "b" * 64},
              corpus={"percorso": "${DATA_ROOT}/mm-1", "manifest_sha256": provenance.sha256_file(corpus / "manifest.json")},
              valutazione__insiemi={"percorso": "${DATA_ROOT}/insiemi",
                                    "manifest_sha256": provenance.sha256_file(sets / "manifest.json")},
              valutazione__valuta_ai_passi=[2], valutazione__intermedie=["pilota-sviluppo"],
              valutazione__finali=["pilota-sviluppo", "mm-sviluppo"], valutazione__max_nuovi_token=4,
              addestramento__warmup_passi=2, addestramento__checkpoint_ogni_passi=2,
              destinazione="${OUTPUT_ROOT}/runs/prova")
    iniziale = out_root / "iniziale/C"
    m0, _, _ = modello_finto(trainer.valida_config(ricette.config_trainer(ric)), "cpu")
    m0.save_adapter(str(iniziale))
    m0.remove_hooks()
    ric = con(ric, modello__adapter_iniziale__percorso="${OUTPUT_ROOT}/iniziale/C",
              modello__adapter_iniziale__sha256=provenance.sha256_file(iniziale / modeling.ADAPTER_WEIGHTS))
    percorso = scrivi(tmp / "ricette/prova.json", ric)
    cfg = trainer.valida_config(ricette.config_trainer(ric))
    atteso = piani.costruisci(scenes, 0, 1, 16)
    dest = out_root / "runs/prova"
    costruiti.clear()
    try:
        trainer.modello_reale, trainer.pesi, trainer.addestra = modello_finto, pesi_finti, addestra_registrato
        # 1. verifica CPU: stessa preparazione, nessun modello, nessuna scrittura nella destinazione
        code = trainer.esegui_ricetta(percorso, "v1", verifica=True, out=tmp / "verifiche/v1", env=env, log=SILENZIO)
        v = json.loads((tmp / "verifiche/v1/verifica-v1.json").read_text())
        check("verifica: conforme, nessun modello, nessuna chiamata ad addestra, destinazione non creata, CUDA intatta",
              code == 0 and v["esito"] == "conforme" and not costruiti and not chiamate and not dest.exists()
              and v["cuda_inizializzata"] is False and v["gpu"] is None and v["destinazione"]["stato"] == "nuova",
              v.get("errore"))
        check("verifica: piano del costruttore comune, piano.tsv scritto, flusso uguale a quello della preparazione",
              not ricette.differenze(senza(v["piano"], "confronto_preparazione"), atteso.identita())
              and (tmp / "verifiche/v1/piano.tsv").read_text(encoding="utf-8") == atteso.tsv()
              and v["piano"]["confronto_preparazione"]["stesso_flusso"])
        check("verifica: corpus, insiemi, adapter, pesi e config della ricetta",
              v["dati_f1"]["manifest_sha256"] == ric["corpus"]["manifest_sha256"]
              and v["insiemi"]["manifest_sha256"] == ric["valutazione"]["insiemi"]["manifest_sha256"]
              and v["inizializzazione"]["adapter_sha256"] == ric["modello"]["adapter_iniziale"]["sha256"]
              and v["pesi_ricetta"]["uguali_alla_ricetta"] and v["png"]["verificati"] == 50
              and not ricette.differenze(v["config"], cfg) and v["coda_collator"] == "storica"
              and v["ricetta"]["sha256"] == provenance.sha256_file(percorso))
        # 2. avvio ordinario: addestra riceve la config validata e il piano registrato
        code = trainer.esegui_ricetta(percorso, "j1", env=env, device="cpu", log=SILENZIO)
        esito = json.loads((dest / "esito-j1.json").read_text())
        man = json.loads((dest / "manifest-j1.json").read_text())
        c1 = chiamate[-1] if chiamate else {}
        reg = json.loads((dest / "piano.json").read_text()) if (dest / "piano.json").is_file() else None
        check("avvio: conforme, una chiamata ad addestra senza ripresa",
              code == 0 and esito["esito"] == "conforme" and len(chiamate) == 1 and c1["riprendi"] is False
              and c1["run"] == dest, esito.get("errore"))
        check("avvio: addestra riceve la config validata, uguale a config.json della destinazione",
              not ricette.differenze(c1["cfg"], cfg)
              and not ricette.differenze(json.loads((dest / "config.json").read_text()), cfg))
        check("avvio: addestra riceve il piano verificato e registrato (piano.json, piano.tsv)",
              isinstance(c1["piano"], piani.Piano) and c1["piano"] == atteso and reg == atteso.identita()
              and (dest / "piano.tsv").read_text(encoding="utf-8") == atteso.tsv()
              and esito["addestramento"]["piano"] == reg and esito["addestramento"]["piano_registrato"])
        check("avvio: consumati.tsv identico byte per byte a piano.tsv, scene consumate verificate",
              (dest / "consumati.tsv").read_bytes() == (dest / "piano.tsv").read_bytes()
              and esito["addestramento"]["consumati"]["uguali_al_piano"] and esito["addestramento"]["consumati"]["ok"]
              and esito["addestramento"]["inizializzazione_verificata"])
        check("avvio: manifest con ricetta, piano, coda e prodotti dei proiettori; predizioni intermedie e finali",
              man["ricetta"]["sha256"] == provenance.sha256_file(percorso) and man["piano"]["sha256_piano_tsv"] ==
              atteso.identita()["sha256_piano_tsv"] and man["coda_collator"] == "storica"
              and man["modello"]["prodotti_proiettori"] == "fp32"
              and all((dest / "predizioni" / f).is_file() for f in ("pilota-sviluppo-passo-000002.jsonl",
                                                                     "pilota-sviluppo-passo-000004.jsonl",
                                                                     "mm-sviluppo-passo-000004.jsonl")))
        v2 = trainer.esegui_ricetta(percorso, "v2", verifica=True, out=tmp / "verifiche/v2", env=env, log=SILENZIO,
                                    riferimento=dest / "consumati.tsv")
        r2 = json.loads((tmp / "verifiche/v2/verifica-v2.json").read_text())
        check("verifica dopo il run: ripresa compatibile all'ultimo checkpoint, coppie uguali ai consumati",
              v2 == 0 and r2["destinazione"] == {"cartella": str(dest), "stato": "ripresa", "ultimo_checkpoint": "passo-000004"}
              and r2["confronto_consumati"]["coppie_uguali"] and r2["confronto_consumati"]["file_uguale_al_piano_tsv"])
        # 3. stesso comando su un run completo: ripresa senza nuovi passi
        code = trainer.esegui_ricetta(percorso, "j2", env=env, device="cpu", log=SILENZIO)
        e2 = json.loads((dest / "esito-j2.json").read_text())
        check("riavvio di un run completo: ripresa, nessun passo nuovo, consumati invariati",
              code == 0 and chiamate[-1]["riprendi"] is True and e2["addestramento"]["passo_iniziale"] == 4
              and e2["addestramento"]["passo_finale"] == 4
              and (dest / "consumati.tsv").read_bytes() == (dest / "piano.tsv").read_bytes())
        # 4. ripresa con una ricetta diversa: rifiutata prima del modello, destinazione intatta
        prima = sorted(p.name for p in dest.iterdir())
        lr = scrivi(tmp / "ricette/lr.json", con(ric, addestramento__lr=0.002))
        n = len(costruiti)
        check("ripresa con un'altra ricetta (lr) rifiutata prima del modello, destinazione intatta",
              raises(lambda: trainer.esegui_ricetta(lr, "j3", env=env, device="cpu", log=SILENZIO), ValueError,
                     "addestramento.lr")
              and len(costruiti) == n and sorted(p.name for p in dest.iterdir()) == prima)
        # 5. batch cambiato nella sola ricetta
        b8_stessa = scrivi(tmp / "ricette/b8-stessa.json", con(ric, piano__esempi_per_passo=8))
        check("batch 8 con la destinazione del run a batch 16: ripresa rifiutata",
              raises(lambda: trainer.esegui_ricetta(b8_stessa, "j4", env=env, device="cpu", log=SILENZIO), ValueError,
                     "piano.esempi_per_passo"))
        b8 = scrivi(tmp / "ricette/b8.json", con(ric, piano__esempi_per_passo=8, destinazione="${OUTPUT_ROOT}/runs/prova-b8"))
        d8 = out_root / "runs/prova-b8"
        atteso8 = piani.costruisci(scenes, 0, 1, 8)
        interrompi["al_passo"] = 3  # dopo il checkpoint del passo 2, prima di quello del passo 4
        code_i = trainer.esegui_ricetta(b8, "j5", env=env, device="cpu", log=SILENZIO)
        ei = json.loads((d8 / "esito-j5.json").read_text())
        code_r = trainer.esegui_ricetta(b8, "j6", env=env, device="cpu", log=SILENZIO)
        er = json.loads((d8 / "esito-j6.json").read_text())
        scartati = dati.leggi_jsonl(d8 / "passi-scartati.jsonl") if (d8 / "passi-scartati.jsonl").is_file() else []
        check("batch 8: interruzione registrata come non conforme, poi ripresa dal passo 2 fino in fondo",
              code_i == 1 and "InterruzioneSimulata" in ei.get("errore", "") and code_r == 0
              and er["esito"] == "conforme" and chiamate[-1]["riprendi"] is True
              and er["addestramento"]["passo_iniziale"] == 2 and [r["passo"] for r in scartati] == [2, 3],
              (ei.get("errore"), er.get("errore")))
        check("batch 8: addestra riceve il piano a batch 8 (7 lotti, ultimo da 2) con lo stesso flusso del batch 16",
              chiamate[-1]["piano"] == atteso8 and chiamate[-1]["cfg"]["esempi_per_passo"] == 8
              and atteso8.identita()["passi"] == 7 and atteso8.identita()["ultimo_lotto"] == 2
              and atteso8.identita()["sha256_flusso"] == atteso.identita()["sha256_flusso"]
              and (d8 / "consumati.tsv").read_bytes() == (d8 / "piano.tsv").read_bytes() == atteso8.tsv().encode())
        # 6. digest del corpus errato: rifiutato in verifica e nell'avvio, prima del piano
        vero = ric["corpus"]["manifest_sha256"]
        sbagliato = vero[:-1] + ("1" if vero[-1] == "0" else "0")  # come nell'accettazione: solo l'ultima cifra
        errato = scrivi(tmp / "ricette/errato.json", con(ric, corpus__manifest_sha256=sbagliato,
                                                          destinazione="${OUTPUT_ROOT}/runs/prova-errato"))
        n = len(costruiti)
        ce = trainer.esegui_ricetta(errato, "v3", verifica=True, out=tmp / "verifiche/v3", env=env, log=SILENZIO)
        r3 = json.loads((tmp / "verifiche/v3/verifica-v3.json").read_text())
        check("digest del corpus errato: verifica non conforme, errore sul manifest coi due sha256 completi, nessun piano",
              ce == 1 and r3["esito"] == "non conforme" and "corpus.manifest_sha256" in r3["errore"]
              and vero in r3["errore"] and sbagliato in r3["errore"]
              and not (tmp / "verifiche/v3/piano.tsv").exists() and "piano" not in r3, r3.get("errore"))
        check("digest del corpus errato: avvio rifiutato prima del modello, destinazione non creata",
              raises(lambda: trainer.esegui_ricetta(errato, "j7", env=env, device="cpu", log=SILENZIO), ValueError,
                     "corpus.manifest_sha256")
              and len(costruiti) == n and not (out_root / "runs/prova-errato").exists())
        # 7. main(): verifica da riga di comando; avvio ordinario senza CUDA fermato prima di ogni scrittura
        salvati = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "DATA_ROOT", "OUTPUT_ROOT")}
        argv = sys.argv
        try:
            os.environ.update(SLURM_JOB_ID="m1", **env)
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(percorso), "--verifica", "--out", str(tmp / "verifiche/m1")]
            code_m = trainer.main()
            nuova = scrivi(tmp / "ricette/nuova.json", con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-senza-cuda"))
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(nuova)]
            senza_cuda = torch.cuda.is_available() or raises(trainer.main, SystemExit, "CUDA non disponibile")
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(nuova), "--out", str(tmp / "verifiche/m2")]
            out_senza_verifica = raises(trainer.main, SystemExit, "solo con --verifica")
        finally:
            sys.argv = argv
            for k, val in salvati.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
        check("main: ricetta --verifica conforme; senza CUDA l'avvio si ferma prima di scrivere; --out senza --verifica "
              "rifiutato",
              code_m == 0 and (tmp / "verifiche/m1/verifica-m1.json").is_file() and senza_cuda
              and not (out_root / "runs/prova-senza-cuda").exists() and out_senza_verifica)
    finally:
        for k, f in originali.items():
            setattr(trainer, k, f)
        for m in costruiti:
            m.remove_hooks()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_riferimento()
        test_validazione()
        (tmp / "piano").mkdir()
        test_piano(tmp / "piano")
        test_piano_in_addestra()
        test_destinazione(tmp)
        (tmp / "ingresso").mkdir()
        test_ingresso(tmp / "ingresso")
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
