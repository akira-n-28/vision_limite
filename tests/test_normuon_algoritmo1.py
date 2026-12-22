#!/usr/bin/env python3
"""NorMuon (src/limite_vl/optim/normuon.py) contro un riferimento indipendente scritto dall'Algoritmo 1 del report di
Violetto (tests/normuon_riferimento.py, solo codice di test). CPU, nessun download. Le tolleranze stanno in
normuon_riferimento.TOLLERANZE e sono state fissate prima di eseguire questo test.

Controlli:
1. **Coefficienti.** Quelli del modulo sono uguali, cifra per cifra, a quelli trascritti dalla sorgente citata
   (modded-nanogpt @ 4ea6b937); la mappa composta dei valori singolari si riporta come descrizione.
2. **Più passi consecutivi** (6) con gradienti fissi, non uniformi (scale per riga e per colonna fra 0,1 e 10, una
   componente di rango 2) e diversi a ogni passo, su forme con lo stesso orientamento di fc1 e fc2 ridotte di 16 volte
   ([160, 288], [80, 160]), su una matrice alta e una quadrata (gli altri rami delle righe 6-9 e 13), con W_v ("cols") e
   col weight decay cauto (lambda = 1,2 e una colonna di gradiente nulla). Per ogni passo:
   - a ingressi uguali, stadio per stadio: momento, G~, Polar Express iterazione per iterazione contro l'emulazione bf16
     (codice del modulo, ingresso identico) e per intero contro float64, asse, secondo momento, direzione,
     ||Delta|| = ||U||, aggiornamento dei pesi; il primo stadio oltre la tolleranza dice dove nasce uno scarto. Il
     confronto per intero con l'emulazione bf16 è descrittivo (soglia originale superata e diagnosticata, vedi
     normuon_riferimento.TOLLERANZE), con la dispersione fra due emulazioni valide accanto;
   - in traiettoria libera: un riferimento in float64 con il proprio stato, dagli stessi pesi e gradienti.
3. **Asse sulle forme reali** [2560, 4608] e [1280, 2560], con un'ortogonalizzazione sostitutiva economica (l'asse non
   dipende da Polar Express): statistica per colonna, 4.608 e 2.560 valori.
4. **Sensibilità:** l'asse sbagliato, la direzione senza il riscalamento rho/rho' e il Nesterov con mu e 1 - mu
   scambiati danno scarti molto sopra le tolleranze, quindi i controlli li vedrebbero.

    python -B tests/test_normuon_algoritmo1.py [--out risultati.json]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import normuon_riferimento as rif  # noqa: E402
from limite_vl.optim import normuon as modulo  # noqa: E402
from limite_vl.optim.normuon import NorMuon  # noqa: E402

FAILS: list[str] = []
MU, BETA2, ETA, PASSI = 0.95, 0.9, 0.02, 6
SCENARI = (  # nome, forma, lambda, regola, colonna di gradiente nulla
    ("fc1 ridotta [160, 288]", (160, 288), 0.0, "auto", False),
    ("fc2 ridotta [80, 160]", (80, 160), 0.0, "auto", False),
    ("alta [288, 160]", (288, 160), 0.0, "auto", False),
    ("quadrata [96, 96]", (96, 96), 0.0, "auto", False),
    ("W_v, regola cols [80, 160]", (80, 160), 0.0, "cols", False),
    ("weight decay cauto [160, 288], colonna 0 nulla", (160, 288), 1.2, "auto", True),
)


def check(name: str, cond: bool, detail="") -> bool:
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)
    return cond


def gradiente(forma: tuple[int, int], passo: int, seme: int, colonna_nulla: bool) -> torch.Tensor:
    """Gradiente fisso del passo: scale per riga e per colonna log-uniformi in [0,1; 10] (fisse nello scenario), deriva
    delle scale di colonna, rumore gaussiano e una componente di rango 2 diversi a ogni passo, scala 1 + passo."""
    m, n = forma
    fisso = torch.Generator().manual_seed(seme)
    dr = torch.exp(torch.empty(m, dtype=torch.float64).uniform_(-math.log(10), math.log(10), generator=fisso))
    dc = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-math.log(10), math.log(10), generator=fisso))
    g = torch.Generator().manual_seed(seme * 1000 + passo + 1)
    deriva = torch.exp(0.3 * torch.randn(n, dtype=torch.float64, generator=g))
    z = torch.randn(m, n, dtype=torch.float64, generator=g)
    basso = torch.randn(m, 2, dtype=torch.float64, generator=g) @ torch.randn(2, n, dtype=torch.float64, generator=g)
    G = dr[:, None] * (z + 0.5 * basso) * (dc * deriva)[None, :] * (1 + passo)
    if colonna_nulla:
        G[:, 0] = 0
    return G.float()


def scenario(nome: str, forma, lam: float, regola: str, colonna_nulla: bool, seme: int) -> dict:
    torch.manual_seed(seme)
    W0 = (torch.randn(forma) * 0.02).float()
    p = torch.nn.Parameter(W0.clone())
    opt = NorMuon([p], lr=ETA, momentum=MU, beta2=BETA2, weight_decay=lam, reduce=regola)
    libero = rif.Traiettoria(W0, MU, BETA2, ETA, lam, regola)
    passi, esiti = [], []
    for t in range(PASSI):
        G = gradiente(forma, t, seme, colonna_nulla)
        st = opt.state[p]
        B_prec = st["B"].clone() if st else torch.zeros_like(W0)
        W_prec = p.detach().clone()
        p.grad = G.clone()
        cattura = rif.Cattura(modulo)
        with cattura.attiva():
            opt.step()
        c = cattura.chiamate[0]
        r = rif.confronto_passo(c, G, B_prec, opt.state[p]["B"], W_prec, p.detach(), MU, ETA, lam, regola)
        e = rif.esito_passo(r)
        lib = libero.passo(G)
        upd = p.detach().double() - W_prec.double()
        r["traiettoria"] = {
            "momento_B": rif.errore_relativo(opt.state[p]["B"], lib["B"]),
            "ortogonalizzazione_U": rif.errore_relativo(c["U"], lib["U"]),
            "secondo_momento_nu": rif.errore_relativo(c["nu_dopo"], lib["nu"]),
            "direzione_delta": rif.errore_relativo(c["delta"], lib["delta"]),
            "norma_aggiornamento": abs(float(upd.norm()) - float(lib["aggiornamento"].norm())) / float(lib["aggiornamento"].norm()),
            "pesi_W_meno_W0": rif.errore_relativo(p.detach().double() - W0.double(), libero.W - W0.double()),
        }
        tr, tol = r["traiettoria"], rif.TOLLERANZE
        e_tr = {"momento_B": tr["momento_B"] <= tol["fp32"],
                "ortogonalizzazione_U": tr["ortogonalizzazione_U"] <= tol["bf16_contro_fp64"],
                "secondo_momento_nu": tr["secondo_momento_nu"] <= tol["traiettoria_nu_delta"],
                "direzione_delta": tr["direzione_delta"] <= tol["traiettoria_nu_delta"],
                "norma_aggiornamento": tr["norma_aggiornamento"] <= tol["bf16_contro_fp64"],
                "pesi_W_meno_W0": tr["pesi_W_meno_W0"] <= tol["traiettoria_nu_delta"]}
        r["esiti"], r["esiti_traiettoria"] = e, e_tr
        passi.append(r)
        esiti.append(e)
    out = {"nome": nome, "forma": list(forma), "lambda": lam, "regola": regola, "colonna_nulla": colonna_nulla,
           "passi": passi, "primo_scarto_a_ingressi_uguali": rif.primo_scarto(esiti),
           "massimi": {k: max(r[k] for r in passi) for k in (
               "momento_B", "nesterov_G_tilde", "prodotti_errore_max", "ortogonalizzazione_contro_fp64",
               "secondo_momento_nu", "direzione_delta", "norma_delta_contro_norma_U")},
           "descrittivi": {
               "ortogonalizzazione_contro_bf16_emulata_max": max(r["ortogonalizzazione_contro_bf16_emulata"] for r in passi),
               "passi_oltre_la_soglia_originale_bf16_emulata": sum(
                   r["ortogonalizzazione_contro_bf16_emulata"] > rif.TOLLERANZE["bf16_emulata"] for r in passi),
               "dispersione_fra_emulazioni_fp32_fp64_max": max(r["dispersione_fra_emulazioni_fp32_fp64"] for r in passi),
               "per_iterazione_max_contro_accumulo_fp32": max(r["per_iterazione_max_contro_accumulo_fp32"] for r in passi),
               "per_iterazione_max_contro_accumulo_fp64": max(r["per_iterazione_max_contro_accumulo_fp64"] for r in passi),
               "per_iterazione_identiche_fp32": sum(r["per_iterazione_identiche_fp32"] for r in passi),
               "elementi_diversi_nelle_operazioni_elementari": sum(
                   v["elementi_diversi"] for r in passi for v in r["ortogonalizzazione_per_operazione"]["operazioni"].values()
                   if v["tipo"] == "elemento"),
               "emulazione_contro_fp64_max": max(r["emulazione_contro_fp64"] for r in passi),
               "coseno_U_fp64_min": min(r["coseno_U_fp64"] for r in passi)},
           "massimi_traiettoria": {k: max(r["traiettoria"][k] for r in passi) for k in passi[0]["traiettoria"]}}
    ok_stadi = all(all(e.values()) for e in esiti)
    ok_tr = all(all(r["esiti_traiettoria"].values()) for r in passi)
    check(f"{nome}: {PASSI} passi a ingressi uguali, ogni stadio entro tolleranza", ok_stadi,
          f"primo scarto {out['primo_scarto_a_ingressi_uguali']}, massimi "
          + ", ".join(f"{k} {v:.1e}" for k, v in out["massimi"].items()))
    check(f"{nome}: traiettoria libera entro tolleranza", ok_tr,
          ", ".join(f"{k} {v:.1e}" for k, v in out["massimi_traiettoria"].items()))
    d = out["descrittivi"]
    print(f"info {nome}: finale contro emulazione bf16 {d['ortogonalizzazione_contro_bf16_emulata_max']:.1e} "
          f"({d['passi_oltre_la_soglia_originale_bf16_emulata']} passi oltre la soglia originale "
          f"{rif.TOLLERANZE['bf16_emulata']}), dispersione fra due emulazioni {d['dispersione_fra_emulazioni_fp32_fp64_max']:.1e}, "
          f"emulazione contro fp64 {d['emulazione_contro_fp64_max']:.1e}, coseno U/fp64 minimo {d['coseno_U_fp64_min']:.5f}; "
          f"per iterazione contro accumulo fp32 {d['per_iterazione_max_contro_accumulo_fp32']:.1e} "
          f"(identiche {d['per_iterazione_identiche_fp32']}/{5 * PASSI}), contro fp64 {d['per_iterazione_max_contro_accumulo_fp64']:.1e}")
    if colonna_nulla:
        check(f"{nome}: weight decay cauto stretto, la colonna con Delta = 0 non decade",
              torch.equal(p.detach()[:, 0], W0[:, 0]) and lam > 0)
    return out


def asse_forme_reali() -> dict:
    """Un passo di NorMuon su [2560, 4608] e [1280, 2560] con un'ortogonalizzazione sostitutiva (righe normalizzate):
    l'asse e la lunghezza di nu non dipendono da Polar Express."""
    out = {}
    pe = modulo.polar_express
    modulo.polar_express = lambda g: (g / g.norm()).float()
    try:
        for nome, forma in (("fc1", (2560, 4608)), ("fc2", (1280, 2560))):
            m, n = forma
            p = torch.nn.Parameter(torch.zeros(forma))
            opt = NorMuon([p], lr=ETA, momentum=MU, beta2=BETA2, weight_decay=0.0)
            G = gradiente(forma, 0, 7, False)
            p.grad = G
            cattura = rif.Cattura(modulo)
            with cattura.attiva():
                opt.step()
            c = cattura.chiamate[0]
            red = rif.riduzione_varianza(c["U"], torch.zeros(n), BETA2)
            nu = opt.state[p]["nu"]
            out[nome] = {"forma": [m, n], "asse_riga_13": rif.asse(m, n), "reduce_dim_modulo": NorMuon._reduce_dim(torch.Size(forma), "auto"),
                         "lunghezza_nu": int(nu.numel()), "nu_contro_media_per_colonna": rif.errore_relativo(nu, red["nu"])}
            check(f"asse {nome} {forma}: riga 13 → media lungo le righe, una statistica per colonna ({n} valori)",
                  out[nome]["asse_riga_13"] == "righe" and out[nome]["reduce_dim_modulo"] == 0 and nu.numel() == n
                  and out[nome]["nu_contro_media_per_colonna"] <= rif.TOLLERANZE["fp32"], out[nome])
    finally:
        modulo.polar_express = pe
    return out


def sensibilita() -> dict:
    """Mutazioni plausibili danno scarti molto oltre le tolleranze: i controlli hanno potenza."""
    forma, seme = (160, 288), 11
    G = gradiente(forma, 0, seme, False)
    B, Gt = rif.nesterov(torch.zeros(forma), G, MU)
    U = rif.polar_express_64(Gt)
    giusto = rif.riduzione_varianza(U, torch.zeros(forma[1]), BETA2)
    sbagliato = rif.riduzione_varianza(U, torch.zeros(forma[0]), BETA2, "cols")
    senza = U * giusto["sigma"].unsqueeze(0)
    _, Gt_scambiato = rif.nesterov(torch.zeros(forma), G, 1 - MU)
    out = {"asse_sbagliato": rif.errore_relativo(sbagliato["delta"], giusto["delta"]),
           "senza_riscalamento_rho": abs(float(senza.norm()) - float(U.norm())) / float(U.norm()),
           "nesterov_mu_scambiato": rif.errore_relativo(Gt_scambiato, Gt),
           "quattro_iterazioni_invece_di_cinque": None}
    x = Gt.double() / (1.02 * Gt.double().norm() + 1e-6)
    m, n = x.shape
    for a, b, c in rif.COEFFICIENTI[:4]:
        A = x @ x.mT
        x = a * x + (b * A + c * (A @ A)) @ x
    out["quattro_iterazioni_invece_di_cinque"] = rif.errore_relativo(x, U)
    for k in ("asse_sbagliato", "senza_riscalamento_rho", "nesterov_mu_scambiato"):
        check(f"sensibilità: {k} → scarto {out[k]:.2e}, oltre 100 volte la tolleranza fp32", out[k] > 100 * rif.TOLLERANZE["fp32"])

    class ModuloFinto:
        """Stessa interfaccia del modulo (POLAR_EXPRESS_COEFFS letto a ogni chiamata), con una variante dell'algoritmo."""

        def __init__(self, coeff, dtype):
            self.POLAR_EXPRESS_COEFFS, self.dtype = tuple(coeff), dtype

        def polar_express(self, g):
            x = g.to(self.dtype)
            x = x / (1.02 * x.norm() + 1e-6)
            for a, b, c in self.POLAR_EXPRESS_COEFFS:
                A = x @ x.mT if x.shape[0] <= x.shape[1] else x.mT @ x
                x = a * x + ((b * A + c * (A @ A)) @ x if x.shape[0] <= x.shape[1] else x @ (b * A + c * (A @ A)))
            return x.float()

    alterati = [list(c) for c in rif.COEFFICIENTI]
    alterati[1][0] *= 1.001
    for nome, finto in (("iterazioni in fp32 invece che in bf16", ModuloFinto(rif.COEFFICIENTI, torch.float32)),
                        ("a_2 alterato dello 0,1%", ModuloFinto([tuple(c) for c in alterati], torch.bfloat16))):
        r = rif.confronto_per_operazione(finto, Gt.float())
        out[f"per_operazione: {nome}"] = {"ok": r["ok"], "replica_uguale": r["replica_uguale_al_modulo"]}
        check(f"sensibilità del confronto per operazione: {nome} → non superato (replica uguale al modulo "
              f"{sum(r['replica_uguale_al_modulo'])}/{len(r['replica_uguale_al_modulo'])})", not r["ok"])
    print(f"info sensibilità: quattro iterazioni invece di cinque → scarto {out['quattro_iterazioni_invece_di_cinque']:.2e} "
          f"(tolleranza bf16 contro fp64 {rif.TOLLERANZE['bf16_contro_fp64']})")
    return out


def descrizione_coefficienti() -> dict:
    griglia = [10 ** (-4 + 4 * i / 400) for i in range(401)]
    valori = [(s, rif.mappa_composta(s / 1.02)) for s in griglia]
    tratto = [v for s, v in valori if s >= 1e-3]
    return {"mappa_composta_su_[1e-3,1]_dopo_1/1,02": {"min": min(tratto), "max": max(tratto)},
            "mappa_composta_a_1e-4": valori[0][1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    res = {"riferimento": "Algoritmo 1, Appendice A, pagina 28 di arXiv 2611.21646 (tests/normuon_riferimento.py)",
           "tolleranze": rif.TOLLERANZE, "torch": torch.__version__, "piattaforma": platform.platform(),
           "processore": platform.processor(), "parametri": {"mu": MU, "beta2": BETA2, "eta": ETA, "passi": PASSI}}
    res["coefficienti_uguali_alla_sorgente"] = tuple(modulo.POLAR_EXPRESS_COEFFS) == rif.COEFFICIENTI
    check("coefficienti di Polar Express del modulo uguali a quelli di modded-nanogpt @ 4ea6b937",
          res["coefficienti_uguali_alla_sorgente"])
    res["coefficienti"] = descrizione_coefficienti()
    print(f"info coefficienti: {res['coefficienti']}")
    res["scenari"] = [scenario(*s, seme=100 + i) for i, s in enumerate(SCENARI)]
    if os.environ.get("LIMITE_TEST_ESTESI") == "1":
        res["asse_forme_reali"] = asse_forme_reali()
    res["sensibilita"] = sensibilita()
    res["falliti"] = FAILS
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        light = json.loads(json.dumps(res, default=str))
        args.out.write_text(json.dumps(light, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nfalliti:", FAILS or "nessuno")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
