"""Riferimento indipendente di NorMuon, trascritto dall'Algoritmo 1 del report di Limite 1B - Violetto (Appendice A,
pagina 28 di https://arxiv.org/pdf/2611.21646, PDF sha256 03e24b82f715a8bbca60d8e05c761e833c8af203779e4555c73444c1fb959373,
letto il 2026-12-01). Solo codice di test: non importa nulla da limite_vl.optim, salvo dove un controllo deve osservare
l'implementazione (`Cattura`, che avvolge le due funzioni del modulo durante `NorMuon.step`).

Righe dell'algoritmo e funzioni di questo file:
- 1-2, momento di Nesterov in fp32: B_t = mu B_{t-1} + (1 - mu) G_t; G~_t = (1 - mu) G_t + mu B_t (`nesterov`);
- 3-12, Polar Express "bf16, fp32 accumulation": X_0 = bf16(G~); X_0 / (1.02 ||X_0||_F + 1e-6); 5 iterazioni con i rami
  m > n (A = X^T X, X = aX + X(bA + cA^2)) e altrimenti (A = X X^T, X = aX + (bA + cA^2)X).
  Due riferimenti: `polar_express_64`, la stessa ricorsione in float64 senza arrotondamenti (l'algoritmo in aritmetica
  esatta), e `polar_express_bf16_emulata`, che arrotonda a bf16 negli stessi punti dell'espressione e calcola ogni
  prodotto in float64 prima di arrotondarlo (accumulo ampio, risultato bf16);
- 13-19, riduzione di varianza con statistiche in fp32 (`riduzione_varianza`): riga 13, r = colonne se m >= n,
  altrimenti righe; s = media lungo r di U*U, quindi un valore per riga se r = colonne (s in R^m) e uno per colonna se
  r = righe (s in R^n); n_r = dimensione di r; rho = sqrt(n_r sum s) = ||U||_F; nu_t = beta2 nu_{t-1} + (1 - beta2) s;
  sigma = max(nu_t, 1e-10)^(-1/2); rho' = sqrt(n_r sum s sigma^2); Delta = U * sigma (diffusa lungo r) * rho / max(rho', 1e-10);
- 20-21, weight decay cauto stretto e aggiornamento in fp32: C = 1[Delta * W > 0]; W = W - lambda eta^2 (C * W) - eta Delta
  (`aggiornamento`).

Coefficienti di Polar Express (`COEFFICIENTI`): il report dichiara la schedula di Polar Express per 5 iterazioni con
safety factor 2e-2 e cushion 2. I valori sono trascritti da modded-nanogpt (MIT, (c) 2024 Keller Jordan), commit
4ea6b937337a4889b8cfe3f38a93d120048d8f71, train_gpt_medium.py, riga "# Computed for num_iters=5, safety_factor=2e-2,
cushion=2", letto il 2026-12-01 direttamente dalla sorgente e non dal modulo del progetto.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch

COEFFICIENTI = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
EPS32 = float(torch.finfo(torch.float32).eps)

# Tolleranze fissate prima del primo confronto (commit del 2026-12-01, prima di eseguire questi test). Errori relativi
# in norma di Frobenius, ||x - rif||_F / ||rif||_F.
TOLLERANZE = {
    # Stadi in fp32 confrontati a ingressi uguali (momento, statistiche, direzione, ||Delta|| = ||U||): poche decine di
    # ulp fp32 (eps = 1,19e-7) anche con le medie su 4.608 elementi; un errore di formula o d'asse vale 1e-3 o più.
    "fp32": 1e-5,
    # Polar Express dell'implementazione contro l'emulazione bf16 con gli stessi arrotondamenti: differiscono solo per
    # l'ordine di accumulo dei prodotti, che sposta di 1 ulp bf16 (2^-7 relativo) una piccola frazione di elementi e si
    # propaga nelle 5 iterazioni.
    "bf16_emulata": 1e-2,
    # Polar Express dell'implementazione (bf16) contro la stessa ricorsione in float64: arrotondamento unitario bf16
    # 2^-8 = 3,9e-3 per operazione, propagato in 5 iterazioni e amplificato sulle direzioni con valori singolari piccoli.
    "bf16_contro_fp64": 5e-2,
    # Traiettoria libera di più passi: statistiche e direzione dipendono dai quadrati di U, quindi al più il doppio.
    "traiettoria_nu_delta": 1e-1,
}


def errore_relativo(x: torch.Tensor, rif: torch.Tensor) -> float:
    x, rif = x.double(), rif.double()
    den = float(torch.linalg.vector_norm(rif))
    num = float(torch.linalg.vector_norm(x - rif))
    return num / den if den else (0.0 if num == 0 else math.inf)


# ---------------------------------------------------------------- righe 1-2

def nesterov(B_prec: torch.Tensor, G: torch.Tensor, mu: float) -> tuple[torch.Tensor, torch.Tensor]:
    B = mu * B_prec.double() + (1 - mu) * G.double()
    G_tilde = (1 - mu) * G.double() + mu * B
    return B, G_tilde


# ---------------------------------------------------------------- righe 3-12

def _iterazioni(x: torch.Tensor, arrotonda) -> torch.Tensor:
    m, n = x.shape
    for a, b, c in COEFFICIENTI:
        if m > n:  # righe 6-7
            A = arrotonda(x.mT @ x)
            AA = arrotonda(A @ A)
            P = arrotonda(arrotonda(b * A) + arrotonda(c * AA))
            x = arrotonda(arrotonda(a * x) + arrotonda(x @ P))
        else:  # righe 8-9
            A = arrotonda(x @ x.mT)
            AA = arrotonda(A @ A)
            P = arrotonda(arrotonda(b * A) + arrotonda(c * AA))
            x = arrotonda(arrotonda(a * x) + arrotonda(P @ x))
    return x


def polar_express_64(G_tilde: torch.Tensor) -> torch.Tensor:
    """Righe 3-12 in float64, senza il passaggio a bf16: l'algoritmo in aritmetica (quasi) esatta."""
    x = G_tilde.double()
    x = x / (1.02 * torch.linalg.vector_norm(x) + 1e-6)
    return _iterazioni(x, lambda t: t)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float64)


def polar_express_bf16_emulata(G_tilde: torch.Tensor) -> torch.Tensor:
    """Righe 3-12 con un arrotondamento a bf16 dopo ogni operazione dell'espressione (prodotti, multipli, somme, norma,
    divisione), e ogni prodotto calcolato in float64 prima di arrotondarlo: "bf16, fp32 accumulation" a meno
    dell'ordine di accumulo."""
    x = _bf16(G_tilde.double())                                    # riga 3
    norma = _bf16(torch.linalg.vector_norm(x))
    x = _bf16(x / _bf16(_bf16(1.02 * norma) + 1e-6))               # riga 4
    return _iterazioni(x, _bf16)


# ---------------------------------------------------------------- righe 13-19

def asse(m: int, n: int, regola: str = "auto") -> str:
    """Riga 13: "colonne" se m >= n, altrimenti "righe" (r è la dimensione lungo cui si fa la media); "cols" e "rows"
    impongono l'asse, come W_v nel report (sempre colonne)."""
    if regola == "cols":
        return "colonne"
    if regola == "rows":
        return "righe"
    if regola != "auto":
        raise ValueError(regola)
    return "colonne" if m >= n else "righe"


def riduzione_varianza(U: torch.Tensor, nu_prec: torch.Tensor, beta2: float, regola: str = "auto") -> dict:
    """Righe 13-19 in float64. Restituisce asse, s, n_r, rho, nu, sigma, rho', Delta."""
    U = U.double()
    m, n = U.shape
    r = asse(m, n, regola)
    if r == "colonne":  # media lungo le colonne: un valore per riga
        s, n_r = (U * U).sum(dim=1) / n, n
    else:  # media lungo le righe: un valore per colonna
        s, n_r = (U * U).sum(dim=0) / m, m
    rho = math.sqrt(n_r * float(s.sum()))
    nu = beta2 * nu_prec.double() + (1 - beta2) * s
    sigma = nu.clamp_min(1e-10).rsqrt()
    rho_p = math.sqrt(n_r * float((s * sigma * sigma).sum()))
    sig = sigma.unsqueeze(1) if r == "colonne" else sigma.unsqueeze(0)
    delta = U * sig * (rho / max(rho_p, 1e-10))
    return {"asse": r, "s": s, "n_r": n_r, "rho": rho, "nu": nu, "sigma": sigma, "rho_p": rho_p, "delta": delta}


# ---------------------------------------------------------------- righe 20-21

def aggiornamento(W: torch.Tensor, delta: torch.Tensor, eta: float, lam: float) -> torch.Tensor:
    """W_t - W_{t-1} secondo le righe 20-21, in float64."""
    W, delta = W.double(), delta.double()
    C = (delta * W > 0).double()
    return -lam * eta * eta * (C * W) - eta * delta


# ---------------------------------------------------------------- osservazione dell'implementazione

class Cattura:
    """Durante `NorMuon.step` avvolge `polar_express` e `normuon_direction` del modulo limite_vl.optim.normuon e ne
    registra ingressi e uscite, nell'ordine delle chiamate: G~ (ingresso di Polar Express), U (uscita), nu prima e dopo,
    Delta. Non cambia i valori calcolati."""

    def __init__(self, modulo):
        self.modulo = modulo
        self.chiamate: list[dict] = []

    @contextmanager
    def attiva(self):
        pe, nd = self.modulo.polar_express, self.modulo.normuon_direction

        def pe_spia(g):
            u = pe(g)
            self.chiamate.append({"G_tilde": g.detach().clone(), "U": u.detach().clone()})
            return u

        def nd_spia(u, nu, beta2, r):
            prima = nu.detach().clone()
            d = nd(u, nu, beta2, r)
            self.chiamate[-1].update({"nu_prima": prima, "nu_dopo": nu.detach().clone(), "delta": d.detach().clone(),
                                      "r": r, "beta2": beta2})
            return d

        self.modulo.polar_express, self.modulo.normuon_direction = pe_spia, nd_spia
        try:
            yield self
        finally:
            self.modulo.polar_express, self.modulo.normuon_direction = pe, nd


def confronto_passo(c: dict, G: torch.Tensor, B_prec: torch.Tensor, B_dopo: torch.Tensor, W_prec: torch.Tensor,
                    W_dopo: torch.Tensor, mu: float, eta: float, lam: float, regola: str = "auto") -> dict:
    """Confronto a ingressi uguali di un passo dell'implementazione (chiamata catturata c, buffer e pesi prima e dopo)
    con il riferimento: ogni stadio riceve gli ingressi che l'implementazione ha usato davvero, così uno scarto si
    attribuisce allo stadio in cui nasce. Valori: errori relativi in Frobenius."""
    B_rif, Gt_rif = nesterov(B_prec, G, mu)
    U = c["U"]
    emul = polar_express_bf16_emulata(c["G_tilde"])
    esatto = polar_express_64(c["G_tilde"])
    red = riduzione_varianza(U, c["nu_prima"], c["beta2"], regola)
    upd_rif = aggiornamento(W_prec, c["delta"], eta, lam)
    upd = W_dopo.double() - W_prec.double()
    soglia_upd = 4 * EPS32 * float(torch.linalg.vector_norm(W_prec.double())) \
        + TOLLERANZE["fp32"] * float(torch.linalg.vector_norm(upd_rif))
    norma_u = float(torch.linalg.vector_norm(U.double()))
    return {
        "momento_B": errore_relativo(B_dopo, B_rif),
        "nesterov_G_tilde": errore_relativo(c["G_tilde"], Gt_rif),
        "ortogonalizzazione_contro_bf16_emulata": errore_relativo(U, emul),
        "ortogonalizzazione_contro_fp64": errore_relativo(U, esatto),
        "asse_riferimento": red["asse"],
        "asse_implementazione": "colonne" if c["r"] == 1 else "righe",
        "lunghezza_nu": int(c["nu_dopo"].numel()),
        "secondo_momento_nu": errore_relativo(c["nu_dopo"], red["nu"]),
        "direzione_delta": errore_relativo(c["delta"], red["delta"]),
        "norma_delta_contro_norma_U": abs(float(torch.linalg.vector_norm(c["delta"].double())) - norma_u) / norma_u,
        "aggiornamento_scarto_assoluto": float(torch.linalg.vector_norm(upd - upd_rif)),
        "aggiornamento_soglia": soglia_upd,
        "norma_aggiornamento": float(torch.linalg.vector_norm(upd)),
        "norma_aggiornamento_rif": float(torch.linalg.vector_norm(upd_rif)),
    }


def esito_passo(r: dict) -> dict[str, bool]:
    """Ogni stadio del confronto a ingressi uguali contro la sua tolleranza."""
    t = TOLLERANZE
    return {
        "momento_B": r["momento_B"] <= t["fp32"],
        "nesterov_G_tilde": r["nesterov_G_tilde"] <= t["fp32"],
        "ortogonalizzazione_contro_bf16_emulata": r["ortogonalizzazione_contro_bf16_emulata"] <= t["bf16_emulata"],
        "ortogonalizzazione_contro_fp64": r["ortogonalizzazione_contro_fp64"] <= t["bf16_contro_fp64"],
        "asse": r["asse_riferimento"] == r["asse_implementazione"],
        "secondo_momento_nu": r["secondo_momento_nu"] <= t["fp32"],
        "direzione_delta": r["direzione_delta"] <= t["fp32"],
        "norma_delta_contro_norma_U": r["norma_delta_contro_norma_U"] <= t["fp32"],
        "aggiornamento": r["aggiornamento_scarto_assoluto"] <= r["aggiornamento_soglia"],
    }


ORDINE_STADI = ("momento_B", "nesterov_G_tilde", "ortogonalizzazione_contro_bf16_emulata", "ortogonalizzazione_contro_fp64",
                "asse", "secondo_momento_nu", "direzione_delta", "norma_delta_contro_norma_U", "aggiornamento")


def primo_scarto(esiti: list[dict[str, bool]]) -> dict | None:
    """Primo (passo, stadio) oltre la tolleranza, nell'ordine dei passi e poi degli stadi dell'algoritmo; None se nessuno."""
    for t, e in enumerate(esiti):
        for s in ORDINE_STADI:
            if not e[s]:
                return {"passo": t, "stadio": s}
    return None


class Traiettoria:
    """Riferimento libero su più passi: stato proprio (B, nu, W) in float64 con Polar Express in float64, dagli stessi
    pesi iniziali e dagli stessi gradienti dell'implementazione."""

    def __init__(self, W0: torch.Tensor, mu: float, beta2: float, eta: float, lam: float, regola: str = "auto"):
        m, n = W0.shape
        self.W = W0.double().clone()
        self.B = torch.zeros_like(self.W)
        self.nu = torch.zeros(m if asse(m, n, regola) == "colonne" else n, dtype=torch.float64, device=W0.device)
        self.mu, self.beta2, self.eta, self.lam, self.regola = mu, beta2, eta, lam, regola

    def passo(self, G: torch.Tensor) -> dict:
        self.B, Gt = nesterov(self.B, G, self.mu)
        U = polar_express_64(Gt)
        red = riduzione_varianza(U, self.nu, self.beta2, self.regola)
        self.nu = red["nu"]
        upd = aggiornamento(self.W, red["delta"], self.eta, self.lam)
        self.W = self.W + upd
        return {"B": self.B, "U": U, "nu": self.nu, "delta": red["delta"], "aggiornamento": upd}


def mappa_composta(sigma: float) -> float:
    """Valore singolare dopo le 5 iterazioni di Polar Express per un valore singolare iniziale sigma (già normalizzato),
    in float64: p_5(...p_1(sigma)), p_k(x) = a_k x + b_k x^3 + c_k x^5."""
    x = sigma
    for a, b, c in COEFFICIENTI:
        x = a * x + b * x ** 3 + c * x ** 5
    return x
