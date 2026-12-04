#!/usr/bin/env python3
"""Test CPU della diagnosi dei rami ausiliari (scripts/f1_architetture_diagnosi.py, docs/SCHEDA_PILOTA_1.md §20), coi
modelli piccoli veri di tests/test_f1_architetture.py (Violetto di 48 blocchi con MUDD ai siti 24 e 47, SigLIP2 di 27
blocchi). Controlla:
- campione: strati e conteggi, stessa scelta con lo stesso seme e scelta diversa con un altro, strati indipendenti,
  compiti coperti, nessuna coppia ripetuta, righe del riservato mai scelte, grafico PlotQA più lungo incluso, errore se
  uno strato non basta;
- strumenti: forward strumentato con tutti i rami accesi uguale bit per bit al forward del modello; spegnere un ramo con
  l'interruttore dà gli stessi logit e lo stesso stato finale che azzerarne la seconda matrice e il bias d'uscita; la
  ricostruzione della somma coincide con lo stato scritto e una manomissione si vede; controlli dell'interruttore veri
  in B, C, E, F; ripetizione identica;
- arrotondamento: con residui molto sotto il mezzo ulp bf16 nessun elemento cambia e i logit restano uguali; con residui
  grandi cambiano;
- job finto: campione e diagnosi da capo a fondo sulle config reali della serie 2 con checkpoint finti, esiti conformi,
  un record per variante ed esempio, riassunti; campione manomesso o checkpoint non ultimo = non conforme; cartella
  esistente rifiutata.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import json
import os
import sys
import tarfile
import tempfile
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture as FA  # noqa: E402
import f1_architetture_diagnosi as DG  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import IGNORE, IMAGE_PAD_ID  # noqa: E402

FAILS: list[str] = []
VARIANTI = ("B", "C", "E", "F")


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- campione

def riga(pacchetto, i, **kw):
    rid = f"{pacchetto[:2].upper()}{i:04d}"
    base = {"id": rid, "immagine": f"immagini/{rid}.png", "domanda": f"Question {i}?", "risposta": f"A{i}",
            "scena": f"{pacchetto}-{i}", "coppia": f"{pacchetto}-{i}", "compito": "x", "famiglia": None, "stile": None,
            "condizione": None, "sorgente": f"{pacchetto}-{i}", "sha256": f"{i:064x}"}
    base.update(kw)
    return base


def chiavi_finte() -> tuple[dict, dict]:
    ch: dict[str, list[dict]] = {p: [] for p in ("f1-sviluppo-campione", "mm-sviluppo", "mm-sviluppo-stile-nuovo",
                                                 "supplemento-32090")}
    i = 0
    for fam, compiti in (("coord", ("coord/coords", "coord/quadrant", "coord/pair_lr")),
                         ("function", ("function/slope", "function/intersections")),
                         ("polygon", ("polygon/lowest", "polygon/count", "polygon/m_side")), ("shapes", ("shapes/count",))):
        for c in compiti:
            for _ in range(4):
                i += 1
                ch["f1-sviluppo-campione"].append(riga("f1-sviluppo-campione", i, famiglia=fam, compito=c))
    for pac, cond, stili in (("mm-sviluppo", "sviluppo-stili-noti", ("cm/centrata", "colori/legenda-destra", "mono/griglia")),
                             ("mm-sviluppo-stile-nuovo", "sviluppo-stile-nuovo", ("stix/puntini",))):
        for fam, compiti in (("grafici", ("grafici/valore", "grafici/serie", "grafici/confronto")),
                             ("formule", ("formule/dettaglio", "formule/trascrizione")),
                             ("pagine", ("pagine/campo", "pagine/cella", "pagine/unita"))):
            for c in compiti:
                for k in range(6):  # coppie a/b: due righe per coppia
                    i += 1
                    ch[pac].append(riga(pac, i, famiglia=fam, compito=c, stile=stili[k % len(stili)], condizione=cond,
                                        coppia=f"{pac}-{fam}-{c}-{k // 2}"))
    # una riga che nomina il riservato, in uno strato con poche righe
    i += 1
    ch["mm-sviluppo"].append(riga("mm-sviluppo", i, famiglia="grafici", compito="grafici/valore", stile="cm/centrata",
                                  condizione="sviluppo-stili-noti", scena="pilota1-riservato-quadrant-0000"))
    griglie = {"supplemento-32090": {}}
    for c in ("confronto", "massimo", "serie", "valore"):
        for _ in range(4):
            i += 1
            r = riga("supplemento-32090", i, sorgente="plotqa", compito=c)
            ch["supplemento-32090"].append(r)
            griglie["supplemento-32090"][r["id"]] = (24, 40)
    lungo = ch["supplemento-32090"][9]["id"]
    griglie["supplemento-32090"][lungo] = (40, 76)
    for _ in range(8):
        i += 1
        ch["supplemento-32090"].append(riga("supplemento-32090", i, sorgente="unimer", compito="trascrizione"))
    return ch, griglie


def test_campione():
    ch, gr = chiavi_finte()
    el = DG.scegli_campione(ch, gr)
    conteggi = {s[0]: sum(e["strato"] == s[0] for e in el) for s in DG.STRATI}
    check("campione: 40 esempi negli strati registrati", len(el) == 40 and conteggi == {s[0]: s[4] for s in DG.STRATI}, conteggi)
    check("campione: stesso seme, stessa scelta", [e["id"] for e in DG.scegli_campione(ch, gr)] == [e["id"] for e in el])
    altro = DG.scegli_campione(ch, gr, seme=DG.SEME_CAMPIONE + 1)
    check("campione: un altro seme cambia la scelta", [e["id"] for e in altro] != [e["id"] for e in el])
    check("campione: nessuna riga del riservato", not any(DG.riservato(e) for e in el))
    check("campione: nessuna coppia ripetuta", len({(e["pacchetto"], e["coppia"]) for e in el}) == len(el))
    lungo = ch["supplemento-32090"][9]["id"]
    pq = [e for e in el if e["strato"] == "plotqa"]
    check("campione: il grafico PlotQA più lungo entra per primo nello strato", pq[0]["id"] == lungo
          and pq[0]["griglia"] == [40, 76], pq[0])
    graf = [e for e in el if e["strato"] == "grafici/stili-noti"]
    check("campione: compiti coperti (3 compiti in 4 righe) e più stili",
          len({e["compito"] for e in graf}) == 3 and len({e["stile"] for e in graf}) >= 2, [(e["compito"], e["stile"]) for e in graf])
    geo = [e for e in el if e["strato"] == "geometria/coord"]
    check("campione: due compiti diversi in uno strato di geometria da 2", len({e["compito"] for e in geo}) == 2)
    strati2 = tuple((n, p, c, v, 1 if n == "unimer" else k) for n, p, c, v, k in DG.STRATI)
    el2 = DG.scegli_campione(ch, gr, strati=strati2)
    check("campione: strati indipendenti (cambiare uno strato non cambia gli altri)",
          [e["id"] for e in el2 if e["strato"] != "unimer"] == [e["id"] for e in el if e["strato"] != "unimer"])
    # strato con 3 righe normali e 5 del riservato: si scelgono le 3 normali
    piccolo = {"mm-sviluppo": [riga("mm-sviluppo", k, famiglia="pagine", compito="pagine/campo",
                                    scena=("pilota1-riservato-x" if k >= 3 else f"s{k}")) for k in range(8)]}
    sc = DG.scegli_campione(piccolo, {}, strati=(("p", "mm-sviluppo", "famiglia", "pagine", 3),))
    check("campione: le righe del riservato restano fuori anche quando sono la maggioranza",
          sorted(e["id"] for e in sc) == sorted(r["id"] for r in piccolo["mm-sviluppo"][:3]))
    check("campione: errore se lo strato non ha abbastanza coppie diverse",
          raises(lambda: DG.scegli_campione(piccolo, {}, strati=(("p", "mm-sviluppo", "famiglia", "pagine", 4),)), ValueError))


# ---------------------------------------------------------------- strumenti e misure

def esempio_finto(seed: int = 11, h: int = 64, w: int = 96, risposta: str = "first answer"):
    proc = TA.ProcessoreFinto()
    ex = dati.esempio(proc, TA.png(h, w, seed), "Where is L?", risposta, "f1-prefill-vuoto")
    return {k: v for k, v in trainer.collate([ex]).items() if torch.is_tensor(v)}


def posizioni(batch):
    labels = batch["labels"][0]
    pos = (labels[1:] != IGNORE).nonzero()[:, 0]
    return pos, {k: v for k, v in batch.items() if k != "labels"}


def azzera_rami(model, blocchi):
    """Seconda matrice e bias d'uscita a zero (i pesi, non l'interruttore); restituisce i valori per il ripristino."""
    saved = {}
    with torch.no_grad():
        for b in blocchi:
            fc2 = model.aux_projectors[str(b)].fc2
            saved[b] = (fc2.weight.detach().clone(), fc2.bias.detach().clone())
            fc2.weight.zero_()
            fc2.bias.zero_()
    return saved


def ripristina(model, saved):
    with torch.no_grad():
        for b, (w, bias) in saved.items():
            model.aux_projectors[str(b)].fc2.weight.copy_(w)
            model.aux_projectors[str(b)].fc2.bias.copy_(bias)


def test_misure():
    batch = esempio_finto()
    pos, ingresso = posizioni(batch)
    for x in VARIANTI:
        model = TA.variante(x)
        rami = [b for b, _ in model.aux]
        with FA.perturbato(model, rami, sigma=0.1):
            rec = DG.misura_esempio(model, batch, torch.bfloat16)
            nomi = {"ripetizione", "tutti_spenti"} | {f"spento_{b}" for b in rami}
            check(f"{x}: condizioni registrate (ripetizione, un ramo spento alla volta, tutti spenti)",
                  set(rec["condizioni"]) == nomi, sorted(rec["condizioni"]))
            check(f"{x}: controlli dell'interruttore e della somma veri", all(rec["controlli"].values()), rec["controlli"])
            check(f"{x}: ripetizione identica", rec["ripetizione_identica"])
            check(f"{x}: token della risposta (dal primo all'<|endoftext|>) = posizioni confrontate",
                  rec["token_risposta"] == len("first answer") + 1 == rec["condizioni"]["tutti_spenti"]["posizioni"])
            som = rec["somma"]
            check(f"{x}: misure nel punto della somma per ramo, inserimento giusto, ricostruzione coerente",
                  set(som) == {str(b) for b in rami} and all(
                      som[str(b)]["inserimento"] == d and som[str(b)]["coerente"] and som[str(b)]["rapporto"] > 0
                      and som[str(b)]["posizioni"] == rec["token_immagine"] for b, d in model.aux), som)
            check(f"{x}: con residui grandi gli elementi cambiano e tutti spenti cambia i logit e la loss",
                  all(som[str(b)]["frazione_elementi_cambiati"] > 0 for b in rami)
                  and not rec["condizioni"]["tutti_spenti"]["uguali"] and rec["condizioni"]["tutti_spenti"]["delta_loss"] != 0)
            # interruttore = pesi del ramo a zero, bit per bit
            for spenti in ({rami[0]}, {rami[-1]}, set(rami)):
                a = DG.forward_misurato(model, ingresso, pos, spenti)
                saved = azzera_rami(model, spenti)
                try:
                    b = DG.forward_misurato(model, ingresso, pos)
                finally:
                    ripristina(model, saved)
                check(f"{x}: spegnere {sorted(spenti)} con l'interruttore = azzerarne la seconda matrice e il bias",
                      torch.equal(a["logit"], b["logit"]) and torch.equal(a["stato_finale"], b["stato_finale"]))
            on = DG.forward_misurato(model, ingresso, pos)
            model.eval()
            with torch.no_grad():
                h = model(**ingresso).hidden_states[:, pos][0].float()
            check(f"{x}: gli strumenti non cambiano il forward (stato finale uguale bit per bit)", torch.equal(on["stato_finale"], h))
            # manomissione della somma: la ricostruzione se ne accorge
            img = ingresso["input_ids"] == IMAGE_PAD_ID
            cat = on["cat"]
            if x in ("C", "F"):
                d = model.aux[0][1]
                cat["dopo"][d] = cat["dopo"][d].clone()
                cat["dopo"][d][img] += 1.0
            else:
                cat["emb"] = cat["emb"].clone()
                cat["emb"][img] += 1.0
            check(f"{x}: una somma manomessa risulta incoerente",
                  not DG.misure_somma(model, cat, img, torch.bfloat16)[str(model.aux[0][0])]["coerente"])
        with FA.perturbato(model, rami, sigma=1e-12):
            rec_t = DG.misura_esempio(model, batch, torch.bfloat16)
            som = rec_t["somma"]
            # cambia solo dove lo stato è esattamente zero (lì anche 1e-12 supera il mezzo ulp), senza effetto sui logit
            check(f"{x}: residui sotto il mezzo ulp bf16 -> cambiano solo elementi con stato nullo, logit uguali ovunque",
                  all(som[str(b)]["elementi_cambiati"] == som[str(b)]["elementi_cambiati_con_stato_nullo"]
                      and som[str(b)]["rms_scritta"] < 1e-10 for b in rami)
                  and all(c["uguali"] and c["delta_loss"] == 0 for c in rec_t["condizioni"].values())
                  and all(rec_t["controlli"].values()), {b: som[str(b)]["frazione_elementi_cambiati"] for b in rami})
        model.remove_hooks()
    # riassunti
    recs = []
    model = TA.variante("C")
    with FA.perturbato(model, [8, 16], sigma=0.1):
        for k, (h, w) in enumerate(((64, 96), (64, 64), (96, 64))):
            r = DG.misura_esempio(model, esempio_finto(20 + k, h, w), torch.bfloat16)
            r.update(id=f"E{k}", secondi=0.1)
            recs.append(r)
    model.remove_hooks()
    rv = DG.riassumi_variante(recs)
    ts = rv["condizioni"]["tutti_spenti"]
    check("riassunto: quantili per ramo, verso della Δ loss che somma al numero di esempi, esempio dominante",
          set(rv["somma"]) == {"8", "16"} and rv["somma"]["8"]["rapporto"]["n"] == 3
          and ts["esempi_peggiorano_spegnendo"] + ts["esempi_migliorano_spegnendo"] + ts["esempi_invariati"] == 3
          and ts["esempio_dominante"]["id"] in {"E0", "E1", "E2"} and rv["ripetizione_identica_in_tutti"], ts)


# ---------------------------------------------------------------- job finto

PACCHETTI_FINTI = {
    "f1-sviluppo-campione": [("famiglia", "coord", "coord/coords", (64, 64)), ("famiglia", "coord", "coord/quadrant", (64, 96)),
                             ("famiglia", "polygon", "polygon/lowest", (64, 64))],
    "mm-sviluppo": [("famiglia", "grafici", "grafici/valore", (64, 96)), ("famiglia", "grafici", "grafici/serie", (64, 64)),
                    ("famiglia", "formule", "formule/dettaglio", (32, 96))],
    "mm-sviluppo-stile-nuovo": [("famiglia", "formule", "formule/trascrizione", (32, 64)),
                                ("famiglia", "formule", "formule/dettaglio", (32, 96))],
    "supplemento-32090": [("sorgente", "plotqa", "valore", (64, 96)), ("sorgente", "plotqa", "serie", (96, 128)),
                          ("sorgente", "plotqa", "confronto", (64, 64)), ("sorgente", "unimer", "trascrizione", (32, 96)),
                          ("sorgente", "unimer", "trascrizione", (32, 64))],
}
STRATI_FINTI = (("geometria/coord", "f1-sviluppo-campione", "famiglia", "coord", 1),
                ("grafici/stili-noti", "mm-sviluppo", "famiglia", "grafici", 1),
                ("formule/stile-nuovo", "mm-sviluppo-stile-nuovo", "famiglia", "formule", 1),
                ("plotqa", "supplemento-32090", "sorgente", "plotqa", 2),
                ("unimer", "supplemento-32090", "sorgente", "unimer", 1))


def dati_finti(root: Path) -> tuple[Path, Path]:
    data, keys = root / "mm-1", root / "mm-1-chiave"
    files, file_chiave, seed = [], [], 500
    for pac, voci in PACCHETTI_FINTI.items():
        d = data / "valutazione" / pac
        d.mkdir(parents=True)
        (keys / pac).mkdir(parents=True)
        rows, key = [], []
        with tarfile.open(d / "immagini.tar", "w") as tar:
            for i, (campo, valore, compito, (h, w)) in enumerate(voci):
                seed += 1
                png = TA.png(h, w, seed)
                rid = f"{pac[:2].upper()}{i:03d}"
                tpa.tar_add(tar, f"immagini/{rid}.png", png)
                rows.append({"id": rid, "immagine": f"immagini/{rid}.png", "domanda": f"What is {i}?"})
                k = riga(pac, i, compito=compito, risposta=f"ans {i}", sha256=dati.sha256_bytes(png))
                k.update(id=rid, immagine=f"immagini/{rid}.png", domanda=f"What is {i}?", **{campo: valore})
                key.append(k)
        (d / "ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (keys / pac / "chiave.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
        files += [f"valutazione/{pac}/ingressi.jsonl", f"valutazione/{pac}/immagini.tar"]
        file_chiave.append(f"{pac}/chiave.jsonl")
    manifest = {"esito": "conforme", "job_id": "prova",
                "file": [{"file": f, "sha256": provenance.sha256_file(data / f)} for f in files],
                "file_chiave": [{"file": f, "sha256": provenance.sha256_file(keys / f)} for f in file_chiave]}
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data, keys


def checkpoint_finti(root: Path, lm, vision) -> Path:
    collaudo = root / "collaudo"
    for x in VARIANTI:
        cfg = trainer.carica_config(ROOT / "config/runs" / FA.nome_config(x, FA.NOME_LN))
        torch.manual_seed(30 + ord(x))
        model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision)
        with torch.no_grad():
            for b, _ in model.aux:
                model.aux_projectors[str(b)].fc2.weight.normal_(0, 0.05)
                model.aux_projectors[str(b)].norm.weight.add_(0.01)
        d = DG.cartella_checkpoint(collaudo, x, DG.PASSO_DIAGNOSI)
        model.save_adapter(str(d))
        (d.parent / "ULTIMO").write_text(d.name + "\n")
        model.remove_hooks()
    return collaudo


def test_job(tmp: Path):
    lm0, vision0 = TA.componenti()

    def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
        lm, vision = copy.deepcopy(lm0), copy.deepcopy(vision0)
        torch.manual_seed(cfg["seme"])
        model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
        trainer.controlla_modello(cfg, model)
        if adapter is not None:
            model.load_adapter(str(adapter), check_block=controlla_blocco)
        return model, TA.ProcessoreFinto(model.patch_order), {"finto": True, "violetto": "-", "snapshot_encoder": "-"}

    data, keys = dati_finti(tmp)
    collaudo = checkpoint_finti(tmp, lm0, vision0)
    salvati = (trainer.modello_reale, DG.STRATI)
    try:
        trainer.modello_reale = modello_finto
        DG.STRATI = STRATI_FINTI
        code_c = DG.cmd_campione(Namespace(dati=data, chiavi=keys, out=tmp / "campione"))
        cam = json.loads((tmp / "campione" / "campione.json").read_text())
        check("job finto: campione conforme, 6 esempi, PlotQA più lungo incluso, risposte testuali",
              code_c == 0 and cam["esito"] == "conforme" and cam["esempi"] == 6
              and any(e["griglia"] == [6, 8] for e in cam["elenco"] if e["strato"] == "plotqa"), cam["controlli"])
        check("job finto: campione con gli sha256 dei file e delle chiavi",
              all(set(v) >= {"file", "chiave"} for v in cam["pacchetti"].values()))
        args = dict(configs=ROOT / "config/runs", collaudo=collaudo, campione=tmp / "campione" / "campione.json",
                    dati=data, chiavi=keys, passo=DG.PASSO_DIAGNOSI)
        code = DG.cmd_diagnosi(Namespace(**args, out=tmp / "diagnosi", varianti=list(VARIANTI)), device="cpu")
        rep = json.loads((tmp / "diagnosi" / "diagnosi.json").read_text())
        check("job finto: diagnosi conforme, codice 0", code == 0 and rep["esito"] == "conforme",
              {"errore": rep.get("errore"), "falliti": [k for k, v in rep["controlli"].items() if not v]})
        righe = dati.leggi_jsonl(tmp / "diagnosi" / "esempi.jsonl")
        check("job finto: un record per variante ed esempio", len(righe) == 4 * 6
              and {(r["variante"], r["id"]) for r in righe} == {(x, e["id"]) for x in VARIANTI for e in cam["elenco"]})
        pv = rep.get("per_variante", {})
        check("job finto: rami e inserimenti nei riassunti (C dopo 0 e 1, F dopo 0, 1 e 2, B ed E all'ingresso)",
              {b: v["inserimento"] for b, v in pv["C"]["somma"].items()} == {"8": 0, "16": 1}
              and {b: v["inserimento"] for b, v in pv["F"]["somma"].items()} == {"8": 0, "16": 1, "24": 2}
              and all(v["inserimento"] == "ingresso" for x in ("B", "E") for v in pv[x]["somma"].values()))
        check("job finto: checkpoint con sha256 e controlli di adapter, encoder e decoder invariati",
              all(len(rep["checkpoint"][x]["vl_adapter_sha256"]) == 64 for x in VARIANTI)
              and rep["controlli"]["encoder_e_decoder_invariati"] and all(rep["controlli"][f"{x}_adapter_invariato"] for x in VARIANTI))
        check("job finto: ripetizione identica in ogni variante (CPU)", all(pv[x]["ripetizione_identica_in_tutti"] for x in VARIANTI))
        check("job finto: la cartella esistente si rifiuta",
              raises(lambda: DG.cmd_diagnosi(Namespace(**args, out=tmp / "diagnosi", varianti=["C"]), device="cpu")))
        # campione manomesso: sha256 di un'immagine diverso dalla chiave
        cam2 = copy.deepcopy(cam)
        cam2["elenco"][0]["sha256"] = "0" * 64
        (tmp / "campione-manomesso.json").write_text(json.dumps(cam2))
        a2 = {**args, "campione": tmp / "campione-manomesso.json"}
        code2 = DG.cmd_diagnosi(Namespace(**a2, out=tmp / "diagnosi-2", varianti=["C"]), device="cpu")
        rep2 = json.loads((tmp / "diagnosi-2" / "diagnosi.json").read_text())
        check("job finto: campione manomesso = non conforme",
              code2 == 1 and rep2["esito"] == "non conforme"
              and not rep2["controlli"]["campione_registrato_conforme_e_uguale_alle_chiavi"])
        # checkpoint non ultimo
        (DG.cartella_checkpoint(collaudo, "C", DG.PASSO_DIAGNOSI).parent / "ULTIMO").write_text("passo-000013\n")
        code3 = DG.cmd_diagnosi(Namespace(**args, out=tmp / "diagnosi-3", varianti=["C"]), device="cpu")
        rep3 = json.loads((tmp / "diagnosi-3" / "diagnosi.json").read_text())
        check("job finto: checkpoint che non è l'ultimo = non conforme",
              code3 == 1 and not rep3["controlli"][f"C_checkpoint_del_passo_{DG.PASSO_DIAGNOSI}_ultimo_e_della_variante"])
    finally:
        trainer.modello_reale, DG.STRATI = salvati


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_campione()
    test_misure()
    with tempfile.TemporaryDirectory() as td:
        test_job(Path(td))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
