#!/usr/bin/env python3
"""Test dell'encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24): protocollo registrato
(limite_vl.f1_encoder_bf16), confine float32 fra encoder e proiettori in modeling._encode_groups, controlli del
collaudo su modelli piccoli nelle due condizioni e punteggio su chiavi e predizioni finte.

Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_encoder_bf16 as FEB  # noqa: E402
import f1_reiniezione_rms as RR  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_architetture_selezione as TSEL  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402

FAILS: list[str] = []
POST = modeling.AUX_NORM_ORDER_DEFAULT


def check(name: str, ok: bool, detail=None) -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or detail is None else f": {detail}"))
    if not ok:
        FAILS.append(name)


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- protocollo registrato

def test_protocollo():
    path = ROOT / E.CONFIG
    check("config di C3 registrata", provenance.sha256_file(path) == E.CONFIG_SHA256 == S3.CONFIG_SHA256["C3"])
    base = trainer.carica_config(path)
    cfgs = {c: trainer.valida_config(E.config_condizione(base, c)) for c in E.CONDIZIONI}
    check("FP32: la config registrata (vision_precision fp32)", cfgs["FP32"] == base and base["vision_precision"] == "fp32")
    check("BF16: diversa solo per vision_precision", E.differenze_config(cfgs["BF16"], base) == ["vision_precision"]
          and cfgs["BF16"]["vision_precision"] == "bf16")
    check("config_condizione non modifica la config di partenza", base["vision_precision"] == "fp32")
    check("condizione sconosciuta rifiutata", raises(lambda: E.config_condizione(base, "TF32"), ValueError))
    c = FEB.controlli_config(base, {"sha256": E.CONFIG_SHA256}, cfgs)
    check("controlli della config tutti veri", all(c.values()), c)
    check("ordine dei giri alternato", [E.ordine_giro(k) for k in range(4)] == [["FP32", "BF16"], ["BF16", "FP32"]] * 2)
    check("architettura C3: principale 24, rami 8 e 16 dopo i blocchi 0 e 1, rms, post-shuffle",
          E.ARCHITETTURA == (24, ((8, 0), (16, 1)), "rms", "post-shuffle"))
    check("pacchetti: sette di sviluppo, nessun riservato e nessun pacchetto di training",
          len(E.PACCHETTI) == 7 and not any("riservato" in p or "addestramento" in p for p in E.PACCHETTI)
          and sorted(E.PACCHETTI) == sorted(E.PREDIZIONI_ARCHIVIATE_SHA256) == sorted(E.RIGHE_PACCHETTO))
    check("campione della riproduzione: 8 righe come la ricarica del §23", E.RIGHE_CAMPIONE == FA3.RIGHE_RICARICA == 8)
    check("costanti del 32224: componenti coerenti coi punteggi registrati",
          E.COMPONENTI_32224["geometria|pilota-sviluppo|coords"] == (122, 150)
          and E.PUNTEGGI_32224["primario"] == 0.600636146126941 and E.UNIMER_AL_LIMITE_32224 == 35)
    righe = {p: [{"id": f"{p}-{i}"} for i in range(10)] for p in E.PACCHETTI}
    camp = E.campione_riproduzione(righe)
    check("campione della riproduzione: prime 8 righe di ogni pacchetto, 56 in tutto",
          sum(len(v) for v in camp.values()) == 56 and camp["f1-sviluppo"][0] == "f1-sviluppo-0"
          and camp["f1-sviluppo"][-1] == "f1-sviluppo-7")
    check("campione con pacchetti sbagliati rifiutato",
          raises(lambda: E.campione_riproduzione({"f1-sviluppo": []}), ValueError))
    json.dumps(E.CRITERIO)
    check("criterio serializzabile, solo sviluppo", E.CRITERIO["solo_sviluppo"] is True)


def test_lettura():
    sc = FEB.scenari_lettura()
    check("lettura: scenari noti", all(x["ok"] for x in sc.values()), sc)
    base = {k: Fraction(1, 2) for k in S.PUNTEGGI}
    lat = {"FP32": {"ttft": 0.0714, "ampiezza": 0.0005}, "BF16": {"ttft": 0.0600, "ampiezza": 0.0020}}
    r = E.lettura({"FP32": base, "BF16": {**base, "pagine": Fraction(1, 2) - Fraction(51, 1000)}}, lat)
    check("lettura: famiglia oltre −5 esclude BF16 anche se più veloce", r["scelta"] == "FP32" and not r["bf16_ammessa"]
          and r["bf16_piu_veloce"] and "pagine" in r["motivo"], r)
    r = E.lettura({"FP32": base, "BF16": {**base, "primario": Fraction(1, 2) + Fraction(1, 100)}},
                  {"FP32": {"ttft": 0.0714, "ampiezza": 0.0005}, "BF16": {"ttft": 0.0700, "ampiezza": 0.0020}})
    check("lettura: guadagno sotto la variabilità maggiore delle due → FP32", r["scelta"] == "FP32" and r["bf16_ammessa"]
          and abs(r["guadagno_ttft_s"] - 0.0014) < 1e-12 and r["soglia_variabilita_s"] == 0.0020, r)


def test_confronti():
    a = [{"id": "x", "testo": "1", "eos": True, "token_generati": 2}, {"id": "y", "testo": "2", "eos": True, "token_generati": 2}]
    b = copy.deepcopy(a)
    check("predizioni identiche", E.confronta_predizioni(a, b)["identiche"])
    b[1]["eos"] = False
    cf = E.confronta_predizioni(a, b)
    check("EOS diverso conta come uscita diversa", not cf["identiche"] and cf["diversi"] == ["y"] and cf["uguali"] == 1)
    cf = E.confronta_predizioni(a[:1], a)
    check("ID mancante: non identiche", not cf["identiche"] and cf["mancanti"] == ["y"])
    cf = E.confronta_predizioni(a + a[:1], a + a[:1])
    check("duplicati: non identiche", not cf["identiche"] and cf["duplicati"] == 1)
    gr = [["a1", "b1"], ["a2", "b2"], ["a3", "b3"], ["a4", "b4"]]
    corr = {"FP32": {"a1": 1, "b1": 1, "a2": 1, "b2": 1, "a3": 1, "b3": 0, "a4": 0, "b4": 0},
            "BF16": {"a1": 1, "b1": 1, "a2": 1, "b2": 0, "a3": 1, "b3": 1, "a4": 0, "b4": 1}}
    co = E.coppie_coordinate(corr, gr)
    check("coppie delle coordinate: solo FP32, solo BF16, entrambe, nessuna",
          (co["solo_FP32"], co["solo_BF16"], co["entrambe"], co["nessuna"], co["FP32"], co["BF16"]) == (1, 1, 1, 1, 2, 2), co)


# ---------------------------------------------------------------- confine e percorso su modelli piccoli

def coppia_piccola():
    """C3 piccolo con encoder FP32 e con encoder BF16 (stessi pesi arrotondati), stessi pesi del decoder e stesso adapter,
    γ e β casuali nella norm per patch del principale e in block_norm dei rami. Ogni modello ha il suo decoder
    (TA.decoder_nuovo), come nel job: due modelli VL attivi sullo stesso decoder sono rifiutati."""
    _, vis = TA.componenti()
    vis16 = copy.deepcopy(vis).to(torch.bfloat16)
    kw = dict(projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    m32 = TA.variante("C", TA.decoder_nuovo(), vis, vision_precision="fp32", **kw)
    m16 = TA.variante("C", TA.decoder_nuovo(), vis16, vision_precision="bf16", **kw)
    m32.projector = FA3.gamma_beta_casuali(m32.projector)
    g = torch.Generator().manual_seed(7)
    for i, (b, _) in enumerate(m32.aux):
        pr = FA3.gamma_beta_casuali(m32.aux_projectors[str(b)], seme=100 + i)
        with torch.no_grad():  # fc2 dei rami nulla all'inizio: valori casuali, così i rami arrivano allo stato
            pr.fc2.weight.copy_(0.05 * torch.randn(pr.fc2.weight.shape, generator=g))
        m32.aux_projectors[str(b)] = pr
    m16.load_state_dict(m32.adapter_state_dict(), strict=False)
    return m32.eval(), m16.eval()


def test_confine_e_percorso():
    m32, m16 = coppia_piccola()
    from limite_vl.generation import left_pad

    _, ex1, ex2 = TA.lotto_diagnostico()
    lotto = left_pad([ex1, ex2])  # prompt allineati a destra come in generazione, tre immagini
    pu = FEB.pesi_uguali(m32, m16)
    check("pesi: stesso adapter, stesso decoder, encoder BF16 = FP32 arrotondato", pu["ok"], pu)
    cat = {"FP32": FEB.percorso(m32, lotto), "BF16": FEB.percorso(m16, lotto)}
    for k, m in (("FP32", m32), ("BF16", m16)):
        cp = FEB.controlli_percorso(m, cat[k], k)
        check(f"{k}: dtype, confine esatto, norm e fc1 contro float64", cp["ok"],
              {p: {q: v[q] for q in ("dtype_uscita_encoder", "dtype_ingresso", "confine_esatto", "dtype_fc1",
                                     "norm_per_patch", "block_norm", "scarto_fc1_float64")}
               for p, v in cp["proiettori"].items()} | {"tf32": cp["tf32_durante_encoder"], "pln": cp["post_layernorm"]})
        pr = cp["proiettori"]
        check(f"{k}: rami, percorso precedente uguale bit per bit (cast già prima di block_norm)",
              all(pr[str(b)]["percorso_precedente"]["uguale_bit_per_bit"] for b, _ in m.aux))
        check(f"{k}: uscita dell'encoder nel dtype della condizione, post_layernorm compresa",
              all(v["dtype_uscita_encoder"] == E.DTYPE_ENCODER[k] for v in pr.values())
              and cp["post_layernorm"]["uscita"] == E.DTYPE_ENCODER[k])
        rr = RR.verifica_formula(m, lotto)
        check(f"{k}: somma della reiniezione rms in FP32 con un solo arrotondamento", rr["ok"] and rr["modalita"] == "rms")
        check(f"{k}: residui armati in float32", FA3.dtype_residui(m, lotto) == {0: "torch.float32", 1: "torch.float32"},
              FA3.dtype_residui(m, lotto))
        d = FEB.dtype_modello(m, k)
        check(f"{k}: encoder tutto in {E.DTYPE_ENCODER[k]}, proiettori float32, decoder bf16, sdpa",
              list(d["encoder"]) == [E.DTYPE_ENCODER[k]] and list(d["proiettori"]) == ["torch.float32"]
              and list(d["decoder"]) == ["torch.bfloat16"] and d["attenzione"] == {"encoder": "sdpa", "decoder": "sdpa"}
              and d["ok"], d)
    p32, p16 = (FEB.controlli_percorso(m32, cat["FP32"], "FP32")["proiettori"]["principale"],
                FEB.controlli_percorso(m16, cat["BF16"], "BF16")["proiettori"]["principale"])
    check("FP32: percorso precedente del principale uguale bit per bit (.float() non cambia nulla)",
          p32["percorso_precedente"]["uguale_bit_per_bit"])
    check("BF16: il percorso precedente del principale (norm in bf16) è diverso e più lontano dal float64",
          not p16["percorso_precedente"]["uguale_bit_per_bit"]
          and p16["percorso_precedente"]["scarto_fc1_float64"] > 10 * p16["scarto_fc1_float64"], p16)
    # una sola immagine: l'uscita di encode_visual con l'encoder BF16 è quella dei proiettori sulle feature bf16
    # convertite in float32 (con più immagini encode_visual le raggruppa per lunghezza)
    uno = left_pad([ex1])
    c1 = FEB.percorso(m16, uno)
    with torch.no_grad():
        f16, r16 = m16.encode_visual(uno["pixel_values"], uno["pixel_attention_mask"], uno["spatial_shapes"])
        shapes = c1["pin"]["principale"][1]
        atteso = m16.projector(c1["enc"]["principale"].float(), shapes)
        atteso_r = {d: m16.aux_projectors[str(b)](c1["enc"][str(b)].float(), shapes) for b, d in m16.aux}
    check("BF16: encode_visual = proiettori(feature bf16 → float32), uscite float32",
          torch.equal(f16, atteso) and f16.dtype == torch.float32 and sorted(r16) == sorted(atteso_r)
          and all(torch.equal(r16[d], atteso_r[d]) and r16[d].dtype == torch.float32 for d in r16))
    dv = FEB.deriva(cat["FP32"], cat["BF16"])
    check("deriva: misure finite e coseno in [−1, 1]",
          all(0 < v["l2_relativo"] < float("inf") and -1.0000001 <= v["coseno"] <= 1.0000001
              for g in ("encoder", "proiettori") for v in dv[g].values()) and "uguale" in dv["primo_token"], dv)
    check("deriva: encoder BF16 diverso da FP32 (non bit per bit)", dv["encoder"]["principale"]["max_assoluto"] > 0)
    sint = FEB.sintesi_deriva([{"famiglia": "geometria", "deriva": dv}, {"famiglia": "grafici", "deriva": dv}])
    check("sintesi della deriva: tutti e per famiglia", sint["tutti"]["ingressi"] == 2 and sorted(sint) == ["geometria", "grafici", "tutti"])


# ---------------------------------------------------------------- punteggio su predizioni finte

def scrivi_pacchetti(d: Path, keys: dict, errori: dict, senza_eos: set[str] = frozenset()) -> Path:
    for p in E.PACCHETTI:
        rows = TSEL.predizioni_con_errori(keys[p], errori.get(p, set()))
        for r in rows:
            if r["id"] in senza_eos:
                r.update(eos=False, token_generati=E.MAX_NUOVI_TOKEN, testo="nessuna")
        tcp.scrivi(d / f"{p}-passo-{E.PASSO:06d}.jsonl", rows)
    return d


def test_punteggio_finto(tmp: Path):
    ck, pk = TSEL.chiavi_complete(tmp)
    keys = V.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    coords = strutt[S3.COORDINATE]["grappoli"]
    pag = {k["id"] for k in keys["mm-sviluppo"] if k["compito"] == "pagine/cella"}
    unimer = sorted(k["id"] for k in keys["supplemento-32090"] if k["sorgente"] == "unimer")
    # FP32 sbaglia le coppie 0-2 delle coordinate; BF16 le coppie 1-4 (solo FP32: 3 e 4; solo BF16: 0) e le celle
    err32 = {"pilota-sviluppo": {g[0] for g in coords[:3]}}
    err16 = {"pilota-sviluppo": {g[1] for g in coords[1:5]}, "mm-sviluppo": pag}
    arch = scrivi_pacchetti(tmp / "archivio", keys, err32, senza_eos=set(unimer[:2]))
    inf = tmp / "inferenza"
    d32 = scrivi_pacchetti(inf / "FP32" / "predizioni", keys, err32, senza_eos=set(unimer[:2]))
    d16 = scrivi_pacchetti(inf / "BF16" / "predizioni", keys, err16, senza_eos=set(unimer[:3]))
    salvati = {k: copy.deepcopy(getattr(E, k)) for k in ("PREDIZIONI_ARCHIVIATE_SHA256", "RIGHE_PACCHETTO",
                                                         "PUNTEGGI_32224", "COMPONENTI_32224")}
    try:
        E.PREDIZIONI_ARCHIVIATE_SHA256 = {p: provenance.sha256_file(arch / f"{p}-passo-{E.PASSO:06d}.jsonl") for p in E.PACCHETTI}
        E.RIGHE_PACCHETTO = {p: len(keys[p]) for p in E.PACCHETTI}
        st, ct = V.stime_passo(V.valuta_passo(FEB.pacchetti_predizioni(arch), keys), keys, strutt)
        E.PUNTEGGI_32224 = {k: float(x) for k, x in st.items()}
        E.COMPONENTI_32224 = {n: (v["totale_c"], v["totale_n"]) for n, v in ct.items()}
        ck_ok = {"adapter_sha256": E.ADAPTER_SHA256}
        reg = {p: {k: {"sha256": provenance.sha256_file(dd / f"{p}-passo-{E.PASSO:06d}.jsonl"), "secondi": 1.0}
                   for k, dd in (("FP32", d32), ("BF16", d16))} for p in E.PACCHETTI}
        (inf / "inferenza.json").write_text(json.dumps({
            "esito": "conforme", "job_id": "40001", "checkpoint": ck_ok,
            "pacchetti": {p: {"condizioni": reg[p]} for p in E.PACCHETTI},
            "fp32_contro_archivio": {"identiche": True, "uguali": 10, "righe": 10, "disaccordi": [],
                                     "disaccordi_tutti_quasi_pareggi": True},
            "bf16_contro_fp32": {p: {"uguali": 1} for p in E.PACCHETTI}}))
        costi = tmp / "costi"
        (costi / "latenza").mkdir(parents=True)
        fam = {f: 0.07 for f in ("formule", "geometria", "grafici", "pagine", "plotqa", "unimer")}
        sint = {k: {"ttft_s": {"mediana": t, "ampiezza": 0.0005, "per_giro": [t] * 5, "per_famiglia": fam},
                    "prefill_s": {"mediana": t - 0.003, "ampiezza": 0.0004, "per_famiglia": fam},
                    "preparazione_mediana_s": 0.002} for k, t in (("FP32", 0.0714), ("BF16", 0.0650))}
        gpu = {"nome": "GPU finta", "uuid": "GPU-1"}
        (costi / "latenza" / "latenza.json").write_text(json.dumps({
            "formato": FEB.FORMATO["latenza"], "esito": "conforme", "job_id": "40002", "gpu": gpu, "checkpoint": ck_ok,
            "sintesi": sint, "encoder_e_proiettori": {k: {"media_delle_mediane_s": 0.02} for k in E.CONDIZIONI},
            "condizioni": {k: {"parametri_visivi_attivi": 412349520} for k in E.CONDIZIONI},
            "pareggi_esatti": {k: [] for k in E.CONDIZIONI},
            "token_cronometrati": {k: {"misure": 1000, "uguali_a_generate": 1000, "diversi": []} for k in E.CONDIZIONI}}))
        for i, (k, gib) in enumerate((("FP32", 4.2), ("BF16", 3.4))):
            g = {"dopo_il_caricamento_allocata": gib, "dopo_il_caricamento_riservata": gib + 0.1,
                 "dopo_il_caricamento_occupata_dispositivo": gib + 0.6, "picco_inferenza_allocata": gib + 0.3,
                 "picco_inferenza_riservata": gib + 0.5}
            (costi / f"memoria-{k}.json").write_text(json.dumps({
                "esito": "conforme", "condizione": k, "job_id": "40002", "passo_slurm": str(i), "pid": 100 + i, "gpu": gpu,
                "checkpoint": ck_ok, "memoria_gib": g, "memoria_byte": {}, "parametri_byte": {}}))
        args = Namespace(inferenza=inf, costi=costi, archivio=arch, chiave=ck, chiave_pilota=pk, out=tmp / "punteggio")
        code = FEB.cmd_punteggio(args)
        r = json.loads((tmp / "punteggio" / "punteggi.json").read_text())
        check("punteggio finto: valido", code == 0 and r["validi"], sorted(k for k, v in r["controlli"].items() if not v))
        co = r["coordinate"]
        check("coordinate: solo FP32 2, solo BF16 1, FP32 147, BF16 146",
              (co["solo_FP32"], co["solo_BF16"], co["FP32"], co["BF16"]) == (2, 1, 147, 146), co)
        check("riferimento FP32 uguale al «32224» finto", r["riferimento_fp32"]["punteggi_uguali_al_32224"]
              and r["riferimento_fp32"]["componenti_uguali_al_32224"])
        d = r["differenze"]["BF16-FP32"]
        check("BF16 − FP32: pagine negative, IC95 attorno alla stima (a meno dell'arrotondamento)",
              d["pagine"]["differenza"] < 0
              and d["pagine"]["ic95"][0] - 1e-12 <= d["pagine"]["differenza"] <= d["pagine"]["ic95"][1] + 1e-12, d["pagine"])
        su = r["supplemento"]
        check("supplemento: UniMER senza EOS al limite 2 (FP32) e 3 (BF16)",
              su["FP32"]["unimer"]["senza_eos_al_limite_di_32_token"] == 2
              and su["BF16"]["unimer"]["senza_eos_al_limite_di_32_token"] == 3, su)
        check("latenza: FP32 − BF16 = 6,4 ms", abs(r["latenza"]["FP32_meno_BF16_ms"]["ttft"] - 6.4) < 1e-9)
        check("memoria: FP32 − BF16 = 0,8 GiB dopo il caricamento",
              abs(r["memoria"]["FP32_meno_BF16_gib"]["dopo_il_caricamento_allocata"] - 0.8) < 1e-9)
        amm = r["punteggi"]["BF16"]["pagine"] >= r["punteggi"]["FP32"]["pagine"] - 0.05
        check("lettura coerente coi margini", r["lettura"]["bf16_ammessa"] == (amm and r["punteggi"]["BF16"]["primario"]
                                                                               >= r["punteggi"]["FP32"]["primario"] - 0.03)
              and r["lettura"]["scelta"] == ("BF16" if r["lettura"]["bf16_ammessa"] else "FP32"), r["lettura"])
        righe = (tmp / "punteggio" / "per_id.jsonl").read_text().splitlines()
        check("per ID: una riga per ID dei pacchetti valutati",
              len(righe) == sum(len(keys[p]) for p in ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo",
                                                       "mm-sviluppo-stile-nuovo", "supplemento-32090", "f1-sviluppo")))
        check("tabella scritta", "BF16 − FP32" in (tmp / "punteggio" / "TABELLA.md").read_text())
        # predizione alterata dopo l'inferenza: punteggio non valido
        f = d16 / f"mm-sviluppo-passo-{E.PASSO:06d}.jsonl"
        f.write_text(f.read_text().replace('"eos": true', '"eos": false', 1))
        code = FEB.cmd_punteggio(Namespace(**{**vars(args), "out": tmp / "punteggio-2"}))
        r2 = json.loads((tmp / "punteggio-2" / "punteggi.json").read_text())
        check("predizione diversa da quella registrata in inferenza: non valido",
              code == 1 and not r2["validi"] and not r2["controlli"]["predizioni_BF16_mm-sviluppo_registrate_in_inferenza"])
    finally:
        for k, v in salvati.items():
            setattr(E, k, v)


def main() -> int:
    test_protocollo()
    test_lettura()
    test_confronti()
    test_confine_e_percorso()
    with tempfile.TemporaryDirectory() as t:
        test_punteggio_finto(Path(t))
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
