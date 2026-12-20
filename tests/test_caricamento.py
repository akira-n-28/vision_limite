#!/usr/bin/env python3
"""Percorso comune di caricamento di C3 (limite_vl.caricamento) e riferimento scientifico (limite_vl.riferimento_c3):
test dall'esito noto, solo CPU, coi modelli ridotti di tests/test_f1_architetture.py salvati come snapshot nella
disposizione della cache Hugging Face (blob per sha256, model.safetensors collegato) in un HF_HOME temporaneo.

1. Costanti: snapshot e revisioni, ordine delle patch e blocchi uguali ai valori del passo tecnico del job 31878 e del
   trainer; run, passo e checkpoint del riferimento; script operativi senza import dei collaudi e dei moduli
   sperimentali.
2. Config di valutazione dalla config registrata del repository: sha256 registrati, sola vision_precision diversa,
   valida per il trainer.
3. costruisci: snapshot risolti a ogni chiamata, solo quelli di Violetto e dell'encoder della config (con SigLIP2
   Kanana-2 non si consulta), da $HF_HOME/hub e, senza HF_HOME, dalla cache di riserva <repo>/hf/hub; seme della config
   subito prima di from_pretrained (stessa inizializzazione a ogni costruzione, diversa con un altro seme), adapter
   caricato tensore per tensore, blocco controllato salvo controlla_blocco=False, processore col tokenizer di Violetto e
   l'ordine delle patch, pesi contro il nome del blob, ordine delle patch e blocchi controllati.
4. Adapter iniziale riproducibile e confrontabile fra varianti, poi ingresso ricetta col vero modello_reale e i veri
   pesi sui modelli ridotti: verifica CPU e avvio conformi,
   inizializzazione verificata (tensori addestrabili all'ingresso di addestra uguali all'adapter iniziale), decoder
   uguale a Violetto caricato da solo, ripresa dopo un'interruzione con checkpoint, loss e consumati uguali al run
   ininterrotto; pesi diversi dalla ricetta rifiutati.
5. riferimento_c3.carica e algebra_grafico.carica_modelli su un checkpoint ridotto con l'architettura e la config del
   riferimento: controlli, precisioni (encoder BF16, proiettori FP32, decoder BF16), stesso modello di
   trainer.modello_reale con la config di valutazione, checkpoint diverso rifiutato; caricamento selettivo con i
   residenti registrati, confronto dei decoder solo con entrambi i modelli, modello mancante rifiutato.
I confronti una tantum col percorso precedente alla migrazione (moduli delle serie f1-encoder-bf16, f1-efficienza e
pilota1_minibatch) sono alla revisione e295126.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import algebra_grafico as S  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_ricetta as TR  # noqa: E402
from limite_vl import caricamento, kanana_code, limite_code, modeling, processing, provenance  # noqa: E402
from limite_vl import riferimento_c3 as R  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402

FAILS: list[str] = []
SILENZIO = (lambda s: None)
# Moduli dei collaudi e delle serie sperimentali che il caricamento operativo non deve più importare.
SPERIMENTALI = {"pilota1_minibatch", "f1_encoder_bf16", "f1_efficienza", "f1_selezione_3",
                "f1_livello", "f1_architetture", "f1_architetture_3", "f1_reiniezione_rms"}
OPERATIVI = {"src/limite_vl/caricamento.py": SPERIMENTALI | {"pilota1_addestramento", "algebra_grafico"},
             "src/limite_vl/inizializzazione.py": SPERIMENTALI | {"pilota1_addestramento"},
             "src/limite_vl/riferimento_c3.py": SPERIMENTALI | {"pilota1_addestramento", "algebra_grafico"},
             "scripts/pilota1_addestramento.py": SPERIMENTALI,
             "scripts/algebra_grafico.py": SPERIMENTALI | {"pilota1_addestramento"}}
PROCESSORI: list[tuple[str, str]] = []  # (percorso, ordine delle patch) di ogni LimiteVLProcessor.from_pretrained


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


def importati(path: Path) -> set[str]:
    """Moduli importati in un sorgente, a qualunque livello (anche dentro le funzioni), per ultimo componente."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[-1] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.update(a.name for a in node.names)
            if node.module:
                out.add(node.module.split(".")[-1])
    return out


# ---------------------------------------------------------------- snapshot ridotti nella cache HF

def nel_blob(snap: Path, nome: str) -> str:
    """Sposta snap/nome in blobs/<sha256> del repository e lo collega, come la cache Hugging Face."""
    data = snap / nome
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    blobs = snap.parents[1] / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    os.replace(data, blobs / digest)
    data.symlink_to(os.path.relpath(blobs / digest, snap))
    return digest


def hub_piccolo(home: Path) -> dict[str, str]:
    """Violetto e SigLIP2 ridotti (TA.decoder_nuovo, TA.componenti) salvati in home/hub alle revisioni fissate.
    Restituisce gli sha256 di model.safetensors. Il config di Violetto riceve i campi obbligatori del formato Limite."""
    from safetensors.torch import save_file
    from transformers import Siglip2Config

    hub = home / "hub"
    v = hub / f"models--{limite_code.SOURCE_REPO.replace('/', '--')}" / "snapshots" / limite_code.SOURCE_REVISION
    v.mkdir(parents=True)
    TA.decoder_nuovo().save_pretrained(str(v))
    cfg = json.loads((v / "config.json").read_text())
    cfg.update(tokenizer_vocab_size=cfg["vocab_size"], source_format="prova", checkpoint_step=0, checkpoint_world_size=1)
    (v / "config.json").write_text(json.dumps(cfg))
    _, vision = TA.componenti()
    s = hub / f"models--{caricamento.SIGLIP_REPO.replace('/', '--')}" / "snapshots" / caricamento.SIGLIP_REVISION
    s.mkdir(parents=True)
    Siglip2Config(vision_config=vision.config.to_dict()).save_pretrained(str(s))
    save_file({"vision_model." + k: t.contiguous() for k, t in vision.state_dict().items()}, str(s / "model.safetensors"))
    return {"violetto": nel_blob(v, "model.safetensors"), "siglip2": nel_blob(s, "model.safetensors")}


def processore_registrato(cls, path, patch_order="rows", **kw):
    """Al posto di LimiteVLProcessor.from_pretrained (gli snapshot ridotti non hanno il tokenizer): registra percorso e
    ordine delle patch richiesti e restituisce il processore finto dei test con quell'ordine."""
    PROCESSORI.append((str(path), patch_order))
    return TA.ProcessoreFinto(patch_order)


@contextlib.contextmanager
def ambiente_hf(home: Path):
    """HF_HOME temporaneo e processore registrato; ripristina tutto all'uscita."""
    prima = os.environ.get("HF_HOME")
    originale = processing.LimiteVLProcessor.__dict__["from_pretrained"]
    os.environ["HF_HOME"] = str(home)
    processing.LimiteVLProcessor.from_pretrained = classmethod(processore_registrato)
    try:
        yield
    finally:
        processing.LimiteVLProcessor.from_pretrained = originale
        if prima is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prima


def stato(model) -> dict[str, tuple[str, str]]:
    """dtype e sha256 dei byte di ogni parametro e buffer."""
    out = {}
    for n, t in [*model.named_parameters(), *model.named_buffers()]:
        b = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        out[n] = (str(t.dtype), hashlib.sha256(b).hexdigest())
    return out


def adapter(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.adapter_state_dict().items()}


def uguali(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- 1. costanti e dipendenze

def test_costanti():
    check("riferimento: run 32194, passo 3.605 e cartella del checkpoint, encoder BF16 in valutazione",
          R.JOB_RUN == 32194 and R.PASSO == 3605 and R.PRECISIONE_ENCODER == "bf16"
          and R.CHECKPOINT == "outputs/f1-architetture-3/run/C/checkpoint/passo-003605")
    check("caricamento: revisioni, repository, ordine delle patch e blocchi uguali al passo tecnico del 31878",
          caricamento.SIGLIP_REVISION == "cc24074f717b612951c2dead130904ab9b65a81e"
          and caricamento.SIGLIP_REPO == "google/siglip2-so400m-patch16-naflex"
          and caricamento.ORDINE_PATCH == {"siglip2": "rows", "kanana-medium": "blocks", "kanana-tiny": "blocks"}
          and caricamento.ORDINE_PATCH["siglip2"] == modeling.PATCH_ORDER["siglip2"]
          and caricamento.BLOCCHI_ENCODER == {"siglip2": 27} and caricamento.BLOCCHI_DECODER == 48
          and limite_code.SOURCE_REVISION == "b1f3d572ccacb6919f4d64c321b70ba034ddaef2")
    check("trainer: nomi del caricamento dal modulo comune (vl_config, controlla_modello, pesi, blocchi, gpu)",
          all(getattr(trainer, n) is getattr(caricamento, n) for n in (
              "vl_config", "controlla_modello", "pesi", "norm_adapter", "precisione_effettiva", "gpu",
              "BLOCCHI_ENCODER", "BLOCCHI_DECODER")))
    trovati = {f: sorted(importati(ROOT / f) & vietati) for f, vietati in OPERATIVI.items()}
    check("caricamento operativo senza import dei collaudi e dei moduli sperimentali (trainer, algebra, moduli comuni)",
          not any(trovati.values()), trovati)


# ---------------------------------------------------------------- 2. config di valutazione registrata

def test_config_valutazione():
    cfg, controlli = R.config_valutazione()
    check("config di valutazione dal repository: sha256 della config registrata e della condizione BF16, sola "
          "vision_precision diversa", controlli == {"config_C3_registrata": True, "config_condizione_bf16_registrata": True,
                                                    "diversa_solo_per_vision_precision": True}, controlli)
    check("config di valutazione valida per il trainer, con l'encoder BF16",
          not raises(lambda: trainer.valida_config(json.loads(json.dumps(cfg)))) and cfg["vision_precision"] == "bf16")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / R.CONFIG).parent.mkdir(parents=True)
        base = json.loads((ROOT / R.CONFIG).read_text(encoding="utf-8"))
        (root / R.CONFIG).write_text(json.dumps({**base, "seme": base["seme"] + 1}, indent=1), encoding="utf-8")
        _, c2 = R.config_valutazione(root)
    check("config di valutazione: una config diversa da quella registrata non passa i controlli",
          not c2["config_C3_registrata"] and not c2["config_condizione_bf16_registrata"], c2)


# ---------------------------------------------------------------- 3. costruisci, processore, pesi

def cfg_c3() -> dict:
    """Config registrata di C3 (F1/6: blocco 24, rami 8 e 16, rms, post-shuffle), seme della config."""
    return trainer.carica_config(ROOT / R.CONFIG)


def test_snapshot(tmp: Path, home: Path):
    """Snapshot dell'encoder richiesto: con SigLIP2 costruisci e pesi non consultano Kanana-2. HF_HOME precede la
    cache di riserva <repo>/hf/hub; senza HF_HOME C3 si costruisce dalla riserva (una radice di prova il cui hf/ è la
    cache ridotta), mentre Kanana-2 continua a richiedere HF_HOME."""
    cfg = cfg_c3()
    siglip = Path(f"models--{caricamento.SIGLIP_REPO.replace('/', '--')}") / "snapshots" / caricamento.SIGLIP_REVISION
    tiny = "kakaocorp/kanana-2-vision-encoder-tiny"
    riserva = tmp / "radice-riserva"
    riserva.mkdir()
    (riserva / "hf").symlink_to(home)
    chiamate: list[str] = []
    originali = (kanana_code.snapshot, caricamento.ROOT)

    def osserva(repo, hf_home=None):
        chiamate.append(repo)
        return originali[0](repo, hf_home)

    def costruisci_e_pesi() -> tuple:
        try:
            m, _, info = caricamento.costruisci(cfg, "cpu")
            out = (stato(m), info, caricamento.pesi(cfg), None)
            m.remove_hooks()
            return out
        except RuntimeError as exc:
            return None, {}, [], str(exc)

    kanana_code.snapshot = osserva
    try:
        with ambiente_hf(home):
            caricamento.ROOT = tmp / "radice-senza-cache"
            s = caricamento.snapshot_encoder("siglip2")
            st_hf, info, pesi, err = costruisci_e_pesi()
            check("HF_HOME impostata: SigLIP2 da $HF_HOME/hub, prima della cache di riserva; costruisci e pesi senza "
                  "consultare Kanana-2", s == home / "hub" / siglip and err is None and not chiamate
                  and info.get("snapshot_encoder") == str(s) and [p["ok"] for p in pesi] == [True, True],
                  err or chiamate)
            k = caricamento.snapshot_encoder("kanana-tiny")
            check("HF_HOME impostata: Kanana-2 si risolve solo se richiesto, alla revisione fissata",
                  chiamate == [tiny] and k == (home / "hub/models--kakaocorp--kanana-2-vision-encoder-tiny/snapshots"
                                               / kanana_code.REVISIONS[tiny]), chiamate)
            os.environ.pop("HF_HOME")  # ambiente_hf la ripristina all'uscita
            chiamate.clear()
            caricamento.ROOT = riserva
            v, s = caricamento.snapshot_violetto(), caricamento.snapshot_encoder("siglip2")
            st_ris, info, pesi, err = costruisci_e_pesi()
            check("senza HF_HOME: Violetto e SigLIP2 dalla cache di riserva <repo>/hf/hub, stesso modello, pesi "
                  "contro il nome del blob, Kanana-2 non consultato",
                  v == riserva / "hf/hub/models--paradigma-inc--limite-1b-violetto/snapshots" / limite_code.SOURCE_REVISION
                  and s == riserva / "hf/hub" / siglip and err is None and not chiamate
                  and info.get("violetto") == str(v) and info.get("snapshot_encoder") == str(s) and st_ris == st_hf
                  and [p["ok"] for p in pesi] == [True, True], err or chiamate)
            check("senza HF_HOME: Kanana-2 richiede ancora HF_HOME (kanana_code.snapshot)",
                  raises(lambda: caricamento.snapshot_encoder("kanana-tiny"), RuntimeError, "HF_HOME"))
    finally:
        kanana_code.snapshot, caricamento.ROOT = originali


def test_costruisci(home: Path, sha: dict[str, str]):
    cfg = cfg_c3()
    with ambiente_hf(home):
        v, s = caricamento.snapshot_violetto(), caricamento.snapshot_encoder("siglip2")
        check("snapshot risolti da HF_HOME a ogni chiamata, alle revisioni fissate",
              v == home / "hub/models--paradigma-inc--limite-1b-violetto/snapshots" / limite_code.SOURCE_REVISION
              and s == home / "hub/models--google--siglip2-so400m-patch16-naflex/snapshots" / caricamento.SIGLIP_REVISION)
        PROCESSORI.clear()
        m1, p1, i1 = caricamento.costruisci(cfg, "cpu")
        m2, _, _ = caricamento.costruisci(cfg, "cpu")
        m3, _, _ = caricamento.costruisci({**cfg, "seme": cfg["seme"] + 1}, "cpu")
        torch.manual_seed(cfg["seme"])
        m4 = modeling.LimiteVLForConditionalGeneration.from_pretrained(caricamento.vl_config(cfg, str(v), str(s)),
                                                                       dtype=torch.bfloat16, device="cpu")
        a1, a2, a3, a4 = (adapter(m) for m in (m1, m2, m3, m4))
        check("inizializzazione: seme della config subito prima di from_pretrained (stessi tensori a ogni costruzione "
              "e come la costruzione diretta; diversi con un altro seme)",
              uguali(a1, a2) and uguali(a1, a4) and not uguali(a1, a3) and stato(m1) == stato(m2))
        check("processore: tokenizer dello snapshot di Violetto, ordine delle patch di SigLIP2",
              PROCESSORI == [(str(v), "rows")] * 3 and p1.patch_order == "rows" == m1.patch_order)
        check("info: snapshot, precisioni (decoder BF16, encoder FP32 della config storica), blocco e rami",
              i1["violetto"] == str(v) and i1["snapshot_encoder"] == str(s) and i1["ordine_patch"] == "rows"
              and i1["precisione"]["decoder"] == "torch.bfloat16" and i1["precisione"]["encoder_pesi"] == "torch.float32"
              and i1["precisione"]["proiettore"] == "torch.float32" and i1["precisione"]["attenzione_decoder"] == "sdpa"
              and i1["blocco_encoder"]["blocco_effettivo"] == 24 and i1["reiniezione"] == "rms"
              and [(r["blocco_vit"], r["inserimento"]) for r in i1["rami_ausiliari"]] == [(8, 0), (16, 1)]
              and i1["norma_rami"] == "post-shuffle", i1["precisione"])
        check("costruisci non cambia il modo dei prodotti (fp32): la precisione mista la applica il trainer",
              m1.projector_matmul == "fp32" and caricamento.precisione_effettiva(m1)["prodotti_proiettori"] == "fp32")
        # adapter: caricato tensore per tensore; blocco diverso solo con controlla_blocco=False
        with torch.no_grad():
            for t in m1.adapter_state_dict().values():
                t.add_(0.01)
        att = adapter(m1)
        ck = home.parent / "adapter-prova"
        m1.save_adapter(str(ck))
        m5, _, _ = caricamento.costruisci(cfg, "cpu", adapter=ck)
        check("adapter: tensori del file caricati esattamente", uguali(adapter(m5), att))
        altro = {**cfg, "vision_feature_block": 20}
        ok_blocco = raises(lambda: caricamento.costruisci(altro, "cpu", adapter=ck), ValueError)
        m6, _, _ = caricamento.costruisci(altro, "cpu", adapter=ck, controlla_blocco=False)
        check("adapter: blocco del file diverso dalla config rifiutato, ammesso con controlla_blocco=False",
              ok_blocco and uguali(adapter(m6), att) and m6.config.vision_feature_block == 20)
        check("adapter: rami diversi dalla config rifiutati anche con controlla_blocco=False",
              raises(lambda: caricamento.costruisci({**cfg, "rami_ausiliari": [{"blocco_vit": 8, "inserimento": 0}]},
                                                    "cpu", adapter=ck, controlla_blocco=False), ValueError))
        check("controlla_modello: ordine delle patch diverso da quello dell'encoder della config rifiutato",
              raises(lambda: caricamento.controlla_modello({**cfg, "encoder": "kanana-tiny"}, m1), RuntimeError,
                     "ordine delle patch"))
        pesi = caricamento.pesi(cfg)
        check("pesi: sha256 di model.safetensors uguale al nome del blob per Violetto e SigLIP2",
              [(p["modello"], p["sha256"], p["ok"]) for p in pesi] == [("violetto", sha["violetto"], True),
                                                                      ("siglip2", sha["siglip2"], True)], pesi)
        for m in (m1, m2, m3, m4, m5, m6):
            m.remove_hooks()


# ---------------------------------------------------------------- 4. ingresso ricetta col percorso reale

def test_inizializza(tmp: Path, home: Path, sha: dict[str, str]):
    from safetensors.torch import load_file

    base = TR.con(TR.riferimento(), nome="prova", modello__pesi_sha256=sha, modello__adapter_iniziale={"seme": 0},
                  addestramento__ottimizzatore__normuon__tensori=KeyError)

    def genera(caso, **campi):
        env = {"OUTPUT_ROOT": str(tmp / caso)}
        src = TR.scrivi(tmp / caso / "input.json", TR.con(base, **campi))
        rng = torch.get_rng_state()
        percorso = trainer.inizializza(src, env)
        ric, cfg, digest = trainer.carica_ricetta(percorso)
        cartella = percorso.parent
        meta = json.loads((cartella / "inizializzazione.json").read_text())
        file = cartella / modeling.ADAPTER_WEIGHTS
        stato = load_file(str(file))
        ini = ric["modello"]["adapter_iniziale"]
        check(f"{caso}: generatore CPU ripristinato, percorso e impronte effettive",
              torch.equal(rng, torch.get_rng_state()) and ricette.risolvi(ini["percorso"], env) == cartella
              and ini["sha256"] == provenance.sha256_file(file) and meta["ricetta_sha256"] == digest
              and meta["impronta_tensori"] == trainer.impronta_file_adapter(file), ini["sha256"])
        m, _, _ = caricamento.costruisci(cfg, "cpu", adapter=cartella)
        m.set_trainable("f1")
        gruppi = trainer.gruppi_ottimizzatore(cfg, [(n, p) for n, p in m.named_parameters() if p.requires_grad])
        matrici = {k for k in stato if k.endswith((".fc1.weight", ".fc2.weight"))}
        check(f"{caso}: ricarica stretta, addestrabili FP32 e NorMuon sulle sole matrici dei proiettori",
              uguali(stato, adapter(m)) and all(t.dtype == torch.float32 for t in stato.values())
              and set(gruppi) == set(stato) == m.adapter_parameter_names()
              and {k for k, g in gruppi.items() if g == "normuon"} == matrici)
        m.remove_hooks()
        return stato, ini["sha256"]

    with ambiente_hf(home):
        prima = TR.istantanea(home)
        c, digest = genera("c3")
        torch.rand(127)
        bis, digest_bis = genera("bis")
        check("stessa ricetta dopo aver perturbato il generatore: tensori identici", uguali(c, bis))
        check("stessa ricetta: stesso sha256 del safetensors", digest == digest_bis)
        altro, _ = genera("seme", modello__adapter_iniziale__seme=7)
        costanti = set(caricamento.norm_adapter(c)) | {k for k in c if k.startswith("aux_") and ".fc2." in k}
        check("altro seme: cambiano tutti e soli i tensori casuali",
              {k for k in c if torch.equal(c[k], altro[k])} == costanti)
        solo, _ = genera("solo", modello__rami_ausiliari=[], modello__reiniezione="diretta", modello__vision_feature_block=26)
        rami = [{"blocco_vit": 16, "inserimento": 4}, {"blocco_vit": 3, "inserimento": "ingresso"},
                {"blocco_vit": 8, "inserimento": 2}]
        esteso, _ = genera("esteso", modello__rami_ausiliari=rami, modello__reiniezione="diretta", piano__seme=42)
        pre, _ = genera("pre", modello__norma_rami="pre-shuffle")
        check("principale e delimitatori invariati senza rami e con altro blocco principale",
              uguali(solo, {k: t for k, t in c.items() if not k.startswith("aux_")}))
        check("blocco 3 prima di 8 e 16, altri inserimenti, somma diretta e altro seme dati: identici tutti i condivisi",
              uguali(c, {k: t for k, t in esteso.items() if not k.startswith("aux_projectors.3.")}))
        check("pre/post-shuffle: identici tutti i compatibili, norm affini 1 e 0, uscite dei rami nulle",
              all(torch.equal(c[k], pre[k]) for k in c.keys() & pre.keys())
              and all(len(caricamento.norm_adapter(s)) == n and all(
                  bool((s[k] == int(k.endswith(".weight"))).all()) for k in caricamento.norm_adapter(s))
                  and all(not t.any() for k, t in s.items() if k.startswith("aux_") and ".fc2." in k)
                  for s, n in ((c, 6), (esteso, 8), (pre, 6))))
        embed = TA.componenti()[0].get_input_embeddings().weight.detach()
        rows = embed[[modeling.VISION_START_ID, modeling.VISION_END_ID]].float()
        attesi = torch.randn(rows.shape, generator=torch.Generator().manual_seed(1)) * rows.square().mean().sqrt()
        check("seme 0: delimitatori casuali dalla scala delle due righe di Violetto, snapshot intatti",
              torch.equal(c["vision_token_embeds"], attesi) and not torch.equal(attesi, rows) and TR.istantanea(home) == prima)
        for b in (8, 16):
            g = torch.Generator().manual_seed(2026120300 + b)
            w, bias = (c[f"aux_projectors.{b}.fc1.{k}"] for k in ("weight", "bias"))
            limite = 1 / w.shape[1] ** 0.5
            check(f"seme 0: prima matrice e bias del blocco {b} secondo la regola del §18",
                  all(torch.equal(t, torch.empty_like(t).uniform_(-limite, limite, generator=g)) for t in (w, bias)))
        env = {"OUTPUT_ROOT": str(tmp / "c3")}
        salvati = TR.istantanea(tmp / "c3")
        check("seconda pubblicazione rifiutata, file invariati",
              raises(lambda: trainer.inizializza(tmp / "c3/input.json", env), FileExistsError)
              and TR.istantanea(tmp / "c3") == salvati)
        check("NorMuon incoerente: rifiuto senza pubblicazione",
              raises(lambda: genera("invalida", addestramento__ottimizzatore__normuon__tensori=["projector.fc1.weight"]),
                     ValueError, "normuon_sulle_matrici") and not (tmp / "invalida/iniziali/prova").exists())


@contextlib.contextmanager
def addestra_osservata(entrate: list):
    """Solo addestra osservata (TR.addestra_osservato), con i tensori addestrabili registrati all'ingresso; modello_reale
    e pesi restano quelli del trainer."""
    originale = trainer.addestra

    def osserva(model, processor, scenes, pngs, cfg, run, device, **kw):
        entrate.append({"adapter": adapter(model), "decoder": stato(model.language_model), "modello": model,
                        "riprendi": kw.get("riprendi")})
        return TR.addestra_osservato(model, processor, scenes, pngs, cfg, run, device, **kw)

    trainer.addestra = osserva
    try:
        yield
    finally:
        trainer.addestra = originale
        for e in entrate:
            e.pop("modello").remove_hooks()
        TR.DOPO_PASSO.clear()


def test_ingresso_ricetta(tmp: Path, home: Path, sha: dict[str, str]):
    from safetensors.torch import load_file

    amb = TR.ambiente(tmp / "ingresso")
    env, out_root = amb["env"], amb["out_root"]
    prep = TR.con(amb["ric"], modello__pesi_sha256=dict(sha), destinazione="${OUTPUT_ROOT}/runs/reale",
                  modello__adapter_iniziale={"seme": 0})
    entrate: list[dict] = []
    with ambiente_hf(home), addestra_osservata(entrate):
        PROCESSORI.clear()
        percorso = trainer.inizializza(TR.scrivi(tmp / "ricette/reale.json", prep), env)
        iniziale = percorso.parent
        ric = ricette.carica(percorso)
        cv = trainer.esegui_ricetta(percorso, "v-reale", verifica=True, out=tmp / "verifiche/v-reale", env=env, log=SILENZIO)
        ver = json.loads((tmp / "verifiche/v-reale/verifica-v-reale.json").read_text())
        check("ricetta, verifica CPU coi pesi reali dei modelli ridotti: conforme, nessun modello costruito",
              cv == 0 and ver["esito"] == "conforme" and ver["pesi_ricetta"]["uguali_alla_ricetta"] and not entrate
              and not PROCESSORI, ver.get("errore"))
        sbagliata = TR.scrivi(tmp / "ricette/pesi-diversi.json",
                              TR.con(ric, modello__pesi_sha256={**sha, "violetto": "c" * 64}))
        cs = trainer.esegui_ricetta(sbagliata, "v-pesi", verifica=True, out=tmp / "verifiche/v-pesi", env=env, log=SILENZIO)
        check("ricetta: pesi di Violetto diversi dalla ricetta rifiutati", cs != 0, cs)
        c1 = trainer.esegui_ricetta(percorso, "r1", env=env, device="cpu", log=SILENZIO)
        dest = out_root / "runs/reale"
        esito = json.loads((dest / "esito-r1.json").read_text())
        man = json.loads((dest / "manifest-r1.json").read_text())
        file0 = {k: v for k, v in load_file(str(iniziale / modeling.ADAPTER_WEIGHTS)).items()}
        e0 = entrate[0] if entrate else {}
        violetto = caricamento.carica_violetto("cpu")
        check("ricetta, avvio col vero modello_reale: conforme, inizializzazione verificata dal trainer",
              c1 == 0 and esito["esito"] == "conforme" and esito["addestramento"]["inizializzazione_verificata"]
              and esito["addestramento"]["passo_iniziale"] == 0 and e0.get("riprendi") is False, esito.get("errore"))
        check("ricetta: tensori addestrabili all'ingresso di addestra uguali all'adapter iniziale (controlla_blocco=False)",
              bool(e0) and uguali(e0["adapter"], file0))
        check("ricetta: decoder di C3 uguale tensore per tensore e dtype a Violetto caricato da solo (carica_violetto)",
              bool(e0) and e0["decoder"] == stato(violetto))
        check("ricetta: manifest con gli snapshot del percorso comune, precisioni e pesi verificati",
              man["modello"]["violetto"] == str(caricamento.snapshot_violetto())
              and man["modello"]["snapshot_encoder"] == str(caricamento.snapshot_encoder("siglip2"))
              and man["modello"]["ordine_patch"] == "rows" and man["modello"]["prodotti_proiettori"] == "fp32"
              and man["precisione"]["addestramento"] == man["precisione"]["attesa"]
              and man["pesi_ricetta"]["uguali_alla_ricetta"], man.get("pesi_ricetta"))
        check("ricetta: processore del percorso comune (tokenizer di Violetto, ordine rows)",
              PROCESSORI == [(str(caricamento.snapshot_violetto()), "rows")], PROCESSORI)
        # interruzione dopo il checkpoint del passo 2 e ripresa: adapter del checkpoint con controlla_blocco=True
        rip = TR.scrivi(tmp / "ricette/ripresa.json", TR.con(ric, destinazione="${OUTPUT_ROOT}/runs/ripresa"))
        n0 = len(entrate)
        TR.DOPO_PASSO[3] = TR.interrompi
        c2a = trainer.esegui_ricetta(rip, "p1", env=env, device="cpu", log=SILENZIO)
        c2b = trainer.esegui_ricetta(rip, "p2", env=env, device="cpu", log=SILENZIO)
        dr = out_root / "runs/ripresa"
        er = json.loads((dr / "esito-p2.json").read_text())
        ok_ck, nomi = TR.checkpoint_uguali(dr, dest)
        from limite_vl import pilota1_dati as dati

        pa, pb = dati.leggi_jsonl(dr / "passi.jsonl"), dati.leggi_jsonl(dest / "passi.jsonl")
        check("ricetta: interrotta dopo il passo 3 e ripresa dal checkpoint del passo 2 (uscite 1 e 0)",
              (c2a, c2b) == (1, 0) and er["esito"] == "conforme" and er["addestramento"]["passo_iniziale"] == 2
              and [e["riprendi"] for e in entrate[n0:]] == [False, True], (c2a, c2b, er.get("errore")))
        check("ricetta: ripresa con checkpoint (adapter, ottimizzatore, schedule), loss e consumati uguali al run "
              "ininterrotto", ok_ck and nomi == ["passo-000002", "passo-000004"]
              and [r["loss"] for r in pa] == [r["loss"] for r in pb]
              and (dr / "consumati.tsv").read_bytes() == (dest / "consumati.tsv").read_bytes(), nomi)
        violetto = None


# ---------------------------------------------------------------- 5. riferimento C3 e algebra

def radice_riferimento(tmp: Path, home: Path) -> tuple[Path, str]:
    """Radice di prova con la config registrata di C3 e un checkpoint ridotto in passo-003605: adapter di C3 con la
    config del run (encoder FP32, come il run 32194) e i tensori spostati dall'inizializzazione."""
    root = tmp / "radice"
    (root / R.CONFIG).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / R.CONFIG, root / R.CONFIG)
    with ambiente_hf(home):
        m, _, _ = caricamento.costruisci(cfg_c3(), "cpu")
        with torch.no_grad():
            for t in m.adapter_state_dict().values():
                t.add_(0.02)
        m.save_adapter(str(root / R.CHECKPOINT))
        m.remove_hooks()
    return root, provenance.sha256_file(root / R.CHECKPOINT / modeling.ADAPTER_WEIGHTS)


@contextlib.contextmanager
def riferimento_di_prova(root: Path, sha: str):
    prima = (R.ROOT, R.ADAPTER_SHA256)
    R.ROOT, R.ADAPTER_SHA256 = root, sha
    try:
        yield
    finally:
        R.ROOT, R.ADAPTER_SHA256 = prima


def test_riferimento(tmp: Path, home: Path):
    from safetensors.torch import load_file

    root, sha = radice_riferimento(tmp, home)
    ck = root / R.CHECKPOINT
    with ambiente_hf(home), riferimento_di_prova(root, sha):
        info_ck = R.controlla_checkpoint(ck)
        check("checkpoint ridotto: architettura del riferimento, impronta e passo riconosciuti",
              info_ck["ok"] and json.loads(json.dumps(info_ck["architettura"])) == [24, [[8, 0], [16, 1]], "rms",
                                                                                   "post-shuffle"], info_ck)
        ref = R.carica("cpu")
        c3 = ref["modello"]
        check("riferimento: controlli di config e precisioni tutti superati (encoder BF16, proiettori FP32, decoder BF16)",
              ref["controlli"] == {k: True for k in ("config_C3_registrata", "config_condizione_bf16_registrata",
                                                     "diversa_solo_per_vision_precision", "encoder_bf16",
                                                     "proiettori_fp32", "decoder_bf16")}, ref["controlli"])
        eff = ref["precisione_effettiva"]
        check("riferimento: precisioni effettive (pesi dell'encoder BF16, calcolo BF16, adapter e prodotti FP32), "
              "in valutazione", eff["encoder_pesi"] == ["torch.bfloat16"] and eff["encoder_calcolo"] == "bf16"
              and eff["adapter"] == ["torch.float32"] and eff["prodotti_proiettori"] == "fp32"
              and set(eff["prodotti_strati"].values()) == {"fp32"} and not c3.training)
        check("riferimento: adapter del checkpoint caricato esattamente",
              uguali(adapter(c3), load_file(str(ck / modeling.ADAPTER_WEIGHTS))))
        vecchio, _, info_v = trainer.modello_reale(ref["cfg"], "cpu", adapter=ck)
        check("riferimento: stesso modello e stesse info di trainer.modello_reale con la config di valutazione",
              stato(c3) == stato(vecchio) and info_v == ref["info"])
        vecchio.remove_hooks()
        c3.remove_hooks()
        # caricamento selettivo dell'algebra
        tutti = S.carica_modelli("cpu")
        reg = S.registro_modelli(tutti)
        check("algebra: default con C3 e Violetto residenti, decoder uguali, residenti registrati nei risultati",
              tutti["residenti"] == ["c3", "violetto"] and reg["residenti"] == ["c3", "violetto"]
              and reg["decoder_uguale"]["uguali"] and reg["decoder_uguale"]["confrontabile"]
              and reg["checkpoint"]["ok"] and all(reg["controlli"].values())
              and set(reg) == {"controlli", "checkpoint", "decoder_uguale", "caricamento_s", "violetto_snapshot",
                               "residenti"}, reg.get("decoder_uguale"))
        solo_c3 = S.carica_modelli("cpu", ("c3",))
        solo_v = S.carica_modelli("cpu", ("violetto",))
        check("algebra: solo C3 (Violetto assente, nessun confronto dei decoder), stesso modello del default",
              solo_c3["residenti"] == ["c3"] and solo_c3.get("violetto") is None and solo_c3["decoder_uguale"] is None
              and stato(solo_c3["c3"]) == stato(tutti["c3"]))
        check("algebra: solo Violetto (processore del percorso comune, nessun controllo di C3), stesso Violetto",
              solo_v["residenti"] == ["violetto"] and solo_v.get("c3") is None and solo_v["decoder_uguale"] is None
              and solo_v["processor"].patch_order == "rows" and stato(solo_v["violetto"]) == stato(tutti["violetto"])
              and S.registro_modelli(solo_v)["controlli"] is None)
        riga_fig = {"id": "X", "condizione": "figura", "immagine": "a.png", "testo": "t"}
        riga_tt = {"id": "X", "condizione": "trascritta_think", "immagine": None, "testo": "t"}
        check("algebra: condizione di un modello non residente rifiutata",
              raises(lambda: S.lotto_modello(solo_v, root, riga_fig, "cpu"), ValueError, "serve c3")
              and raises(lambda: S.lotto_modello(solo_c3, root, riga_tt, "cpu", S.CONTRATTO_THINK), ValueError,
                         "serve violetto"))
        _, batch, img = S.lotto_modello(solo_v, root, riga_tt, "cpu", S.CONTRATTO_THINK)
        check("algebra: Violetto da solo prepara il prompt di solo testo, senza token immagine",
              img is False and not {processing.IMAGE_PAD_ID, processing.VISION_START_ID} & set(batch["input_ids"][0].tolist()))
        check("algebra: modelli richiesti non validi rifiutati",
              all(raises(lambda m=m: S.carica_modelli("cpu", m), ValueError) for m in ((), ("c3", "c3"), ("clip",))))
        for d in (tutti, solo_c3):
            d["c3"].remove_hooks()
        # checkpoint o config diversi dal riferimento: nessun modello
        R.ADAPTER_SHA256 = "0" * 64
        check("riferimento: adapter con impronta diversa rifiutato prima della costruzione",
              raises(lambda: R.carica("cpu"), SystemExit, "checkpoint C3 non conforme"))
        R.ADAPTER_SHA256 = sha
        shutil.copytree(ck, ck.parent / "passo-003604")
        check("riferimento: cartella di un altro passo non riconosciuta",
              not R.controlla_checkpoint(ck.parent / "passo-003604")["ok"])
        (root / R.CONFIG).write_text((root / R.CONFIG).read_text(encoding="utf-8") + "\n", encoding="utf-8")
        check("riferimento: config registrata con byte diversi rifiutata",
              raises(lambda: R.carica("cpu"), SystemExit, "config di valutazione di C3 non conforme"))


if __name__ == "__main__":
    base = os.environ.get("LIMITE_TEST_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
    test_costanti()
    test_config_valutazione()
    with tempfile.TemporaryDirectory(dir=base) as d:
        tmp = Path(d)
        home = tmp / "hf"
        sha = hub_piccolo(home)
        test_snapshot(tmp, home)
        test_costruisci(home, sha)
        test_inizializza(tmp / "inizializza", home, sha)
        test_ingresso_ricetta(tmp, home, sha)
        test_riferimento(tmp, home)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
