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
    # SUPERATA alla prima esecuzione (Mac, 2026-12-01: massimo 1,5e-2) e diagnosticata: a ingresso identico ogni
    # operazione coincide bit per bit salvo rari scarti di 1 ulp nei prodotti, che le 5 iterazioni bf16 amplificano fino
    # a 1e-2; due emulazioni legittime che differiscono solo per l'accumulo (float32 o float64) distano fino a 1,07e-2,
    # e l'errore contro float64 è lo stesso per implementazione ed emulazione. La soglia stava sotto la dispersione fra
    # due calcoli bf16 validi: il confronto finale con l'emulazione resta come misura descrittiva, non come controllo.
    "bf16_emulata": 1e-2,
    # Introdotta dopo quella diagnosi: ogni iterazione del modulo contro la stessa iterazione emulata (accumulo float64)
    # dalla sua uscita precedente. SUPERATA una volta (matrice alta, passo 3: 1,3e-3) e diagnosticata: l'emulazione con
    # accumulo float32, cioè la semantica del report, ha in quel punto la stessa distanza dall'emulazione float64, e le
    # iterazioni del modulo coincidono spesso bit per bit con quella float32 (massimo 8,6e-4). Dentro un'iterazione la
    # cancellazione fra aX, bAX e cA^2X (coefficienti fino a 22) amplifica anche le differenze d'ordine dell'accumulo
    # fp32: il confronto per iterazione resta descrittivo.
    "bf16_per_iterazione": 1e-3,
    # Controllo strutturale adottato dopo le due diagnosi, con criteri da principi primi: ogni operazione di
    # un'iterazione, a ingressi identici, contro la stessa operazione emulata. Multipli, somme e divisione: identici bit
    # per bit (stessa aritmetica fp32 poi bf16); norma: entro 1 ulp bf16 (cambia solo l'ordine della riduzione); prodotti
    # di matrici: entro questa soglia in Frobenius (solo ordine di accumulo; un accumulo in bf16 su migliaia di termini
    # darebbe 1e-2 o più). La replica dell'iterazione è legata al modulo dall'uguaglianza esatta delle iterate.
    "bf16_prodotto": 1e-3,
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


def _prodotto(accumulo: torch.dtype):
    return lambda p, q: _bf16((p.to(accumulo) @ q.to(accumulo)).double())


def _iterazione_emulata(x: torch.Tensor, coeff: tuple[float, float, float], accumulo: torch.dtype) -> torch.Tensor:
    """Una iterazione delle righe 6-9 su x (float64 con valori bf16): ogni prodotto accumulato nel tipo `accumulo` e
    arrotondato a bf16, ogni multiplo e ogni somma arrotondati a bf16, nell'ordine dell'espressione."""
    a, b, c = coeff
    mm = _prodotto(accumulo)
    m, n = x.shape
    if m > n:
        A = mm(x.mT, x)
        P = _bf16(_bf16(b * A) + _bf16(c * mm(A, A)))
        return _bf16(_bf16(a * x) + mm(x, P))
    A = mm(x, x.mT)
    P = _bf16(_bf16(b * A) + _bf16(c * mm(A, A)))
    return _bf16(_bf16(a * x) + mm(P, x))


def polar_express_bf16_emulata(G_tilde: torch.Tensor, accumulo: torch.dtype = torch.float64) -> torch.Tensor:
    """Righe 3-12 con un arrotondamento a bf16 dopo ogni operazione dell'espressione (prodotti, multipli, somme, norma,
    divisione), e ogni prodotto accumulato in `accumulo` prima di arrotondarlo: "bf16, fp32 accumulation" a meno
    dell'ordine di accumulo. Due accumuli diversi danno due calcoli bf16 ugualmente validi."""
    x = _bf16(G_tilde.double())                                    # riga 3
    norma = _bf16(torch.linalg.vector_norm(x))
    x = _bf16(x / _bf16(_bf16(1.02 * norma) + 1e-6))               # riga 4
    for coeff in COEFFICIENTI:
        x = _iterazione_emulata(x, coeff, accumulo)
    return x


def iterate_del_modulo(modulo, G_tilde: torch.Tensor) -> list[torch.Tensor]:
    """X_0, ..., X_5 calcolati dal codice di `modulo.polar_express`, troncando per un momento la lista dei coefficienti
    del modulo ai primi k (la funzione la legge a ogni chiamata)."""
    originali, pe = modulo.POLAR_EXPRESS_COEFFS, modulo.polar_express
    try:
        out = []
        for k in range(len(originali) + 1):
            modulo.POLAR_EXPRESS_COEFFS = tuple(originali[:k])
            out.append(pe(G_tilde).double())
    finally:
        modulo.POLAR_EXPRESS_COEFFS = originali
    return out


def confronto_per_iterazione(modulo, G_tilde: torch.Tensor) -> dict:
    """Descrittivo. Ogni iterazione del modulo contro la stessa iterazione emulata dalla sua uscita precedente (ingresso
    identico), con accumulo float32 (la semantica del report) e float64: errori relativi in Frobenius e iterazioni
    identiche bit per bit."""
    xs = iterate_del_modulo(modulo, G_tilde)
    righe = []
    for k in range(1, len(xs)):
        e32 = _iterazione_emulata(xs[k - 1], COEFFICIENTI[k - 1], torch.float32)
        e64 = _iterazione_emulata(xs[k - 1], COEFFICIENTI[k - 1], torch.float64)
        righe.append({"iterazione": k, "contro_accumulo_fp32": errore_relativo(xs[k], e32),
                      "contro_accumulo_fp64": errore_relativo(xs[k], e64), "identica_fp32": bool(torch.equal(xs[k], e32))})
    return {"iterazioni": righe, "max_contro_accumulo_fp32": max(r["contro_accumulo_fp32"] for r in righe),
            "max_contro_accumulo_fp64": max(r["contro_accumulo_fp64"] for r in righe),
            "identiche_fp32": sum(r["identica_fp32"] for r in righe), "iterazioni_totali": len(righe)}


def _ulp_max(x: torch.Tensor, e: torch.Tensor) -> float:
    """Scarto massimo in ulp bf16 (2^-7 del valore atteso) fra due tensori di valori bf16."""
    x, e = x.double(), e.double()
    return float(((x - e).abs() / (e.abs() * 2.0 ** -7)).masked_fill(e == 0, 0.0).max()) if x.numel() else 0.0


def _el(f, *xs):
    """Operazione elemento per elemento come la fa torch su tensori bf16: operandi e scalari in fp32, risultato
    arrotondato a bf16 (restituito in float64)."""
    return _bf16(f(*[x.to(torch.float32) for x in xs]).double())


def _mm(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Prodotto con accumulo ampio (float64, niente TF32 sulla GPU), risultato arrotondato a bf16."""
    return _bf16(p.double() @ q.double())


def confronto_per_operazione(modulo, G_tilde: torch.Tensor, *, traccia=None, quadrato=None) -> dict:
    """Controllo strutturale di Polar Express del modulo. Le iterate X_0..X_5 vengono dal codice del modulo
    (iterate_del_modulo). Una replica in bf16 delle righe 3-12 esegue ogni iterazione dall'iterata precedente del modulo
    e deve dare la stessa iterata bit per bit (così la replica è il codice del modulo); poi ogni operazione della replica
    si confronta con la stessa operazione emulata sui suoi stessi ingressi."""
    xs = iterate_del_modulo(modulo, G_tilde)
    ops: dict[str, list[dict]] = {}

    def registra(nome, x, e, tipo, *operandi):
        ops.setdefault(nome, []).append({"tipo": tipo, "errore": errore_relativo(x, e) if float(e.double().norm()) else 0.0,
                                         "elementi_diversi": int((x.double() != e.double()).sum()),
                                         "ulp_max": _ulp_max(x, e)})
        if traccia is not None:
            traccia["operazioni"].append(dict(k=k, nome=nome, operandi=operandi, replica=x,
                                               riferimento=e, **ops[nome][-1]))

    k = 0
    if traccia is not None:
        traccia.update(iterate=xs, operazioni=[])
    g = G_tilde.to(torch.bfloat16)
    norma = g.norm()
    den = 1.02 * norma + 1e-6
    x0 = g / den
    registra("norma", norma, _bf16(torch.linalg.vector_norm(g.double())), "norma", g)
    registra("1,02 norma + 1e-6", den, _el(lambda t: t + 1e-6, _el(lambda t: t * 1.02, norma)), "elemento", norma)
    registra("X / denominatore", x0, _el(lambda a, b: a / b, g, den), "elemento", g, den)
    replica_uguale = [bool(torch.equal(x0.double(), xs[0]))]
    for k, (a, b, c) in enumerate(COEFFICIENTI, 1):
        x = xs[k - 1].to(torch.bfloat16)
        alta = x.shape[0] > x.shape[1]
        A = x.mT @ x if alta else x @ x.mT
        AA = A @ A if quadrato is None else quadrato(A)
        bA, cAA = b * A, c * AA
        P = bA + cAA
        PX = x @ P if alta else P @ x
        aX = a * x
        X = aX + PX
        registra("A = X^T X o X X^T", A, _mm(x.mT, x) if alta else _mm(x, x.mT), "prodotto",
                 *((x.mT, x) if alta else (x, x.mT)))
        registra("A @ A", AA, _mm(A, A), "prodotto", A, A)
        registra("b * A", bA, _el(lambda t: t * b, A), "elemento", A, b)
        registra("c * (A @ A)", cAA, _el(lambda t: t * c, AA), "elemento", AA, c)
        registra("bA + cA^2", P, _el(lambda s, t: s + t, bA, cAA), "elemento", bA, cAA)
        registra("X P o P X", PX, _mm(x, P) if alta else _mm(P, x), "prodotto", *((x, P) if alta else (P, x)))
        registra("a * X", aX, _el(lambda t: t * a, x), "elemento", x, a)
        registra("aX + PX", X, _el(lambda s, t: s + t, aX, PX), "elemento", aX, PX)
        replica_uguale.append(bool(torch.equal(X.double(), xs[k])))
    sintesi = {}
    for nome, righe in ops.items():
        sintesi[nome] = {"tipo": righe[0]["tipo"], "errore_max": max(r["errore"] for r in righe),
                         "elementi_diversi": sum(r["elementi_diversi"] for r in righe),
                         "ulp_max": max(r["ulp_max"] for r in righe)}
    t = TOLLERANZE["bf16_prodotto"]
    ok = {nome: (s["elementi_diversi"] == 0 if s["tipo"] == "elemento" else s["ulp_max"] <= 1.0 if s["tipo"] == "norma"
                 else s["errore_max"] <= t) for nome, s in sintesi.items()}
    finale = modulo.polar_express(G_tilde).double()
    if traccia is not None:
        traccia.update(riesecuzione=finale)
    return {"replica_uguale_al_modulo": replica_uguale, "operazioni": sintesi, "esiti": ok,
            "ok": all(replica_uguale) and all(ok.values()),
            "uguale_alla_fine_di_polar_express": bool(torch.equal(xs[-1], finale))}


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

@contextmanager
def replica(c):
    """Riproduce il backend osservato all'ingresso del polare, anche a step già concluso."""
    mat = torch.backends.cuda.matmul
    prima = (mat.allow_bf16_reduced_precision_reduction, mat.allow_bf16_reduced_precision_reduction_split_k)
    atteso = c["backend_bf16"]
    try:
        if prima != atteso:
            mat.allow_bf16_reduced_precision_reduction = atteso
        yield
    finally:
        if prima != atteso:
            mat.allow_bf16_reduced_precision_reduction = prima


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
            stato = self.modulo.stato_bf16()
            u = pe(g)
            self.chiamate.append({"backend_bf16": stato, "G_tilde": g.detach().clone(), "U": u.detach().clone(), "id_uscita": id(u)})
            return u

        def nd_spia(u, nu, beta2, r):
            prima = nu.detach().clone()
            d = nd(u, nu, beta2, r)
            self.chiamate[-1].update({"nu_prima": prima, "nu_dopo": nu.detach().clone(), "delta": d.detach().clone(),
                                      "r": r, "beta2": beta2, "id_nu": id(nu),
                                      "stessa_uscita": id(u) == self.chiamate[-1]["id_uscita"]})
            return d

        self.modulo.polar_express, self.modulo.normuon_direction = pe_spia, nd_spia
        try:
            yield self
        finally:
            self.modulo.polar_express, self.modulo.normuon_direction = pe, nd


def confronto_passo(c: dict, G: torch.Tensor, B_prec: torch.Tensor, B_dopo: torch.Tensor, W_prec: torch.Tensor,
                    W_dopo: torch.Tensor, mu: float, eta: float, lam: float, regola: str = "auto", *, traccia=None, quadrato=None) -> dict:
    """Confronto a ingressi uguali di un passo dell'implementazione (chiamata catturata c, buffer e pesi prima e dopo)
    con il riferimento: ogni stadio riceve gli ingressi che l'implementazione ha usato davvero, così uno scarto si
    attribuisce allo stadio in cui nasce. Valori: errori relativi in Frobenius."""
    B_rif, Gt_rif = nesterov(B_prec, G, mu)
    U = c["U"]
    emul = polar_express_bf16_emulata(c["G_tilde"])
    emul32 = polar_express_bf16_emulata(c["G_tilde"], torch.float32)
    esatto = polar_express_64(c["G_tilde"])
    import limite_vl.optim.normuon as modulo  # solo per rieseguire il codice del modulo iterazione per iterazione
    with replica(c):
        per_op = confronto_per_operazione(modulo, c["G_tilde"], traccia=traccia, quadrato=quadrato)
        per_iter = confronto_per_iterazione(modulo, c["G_tilde"])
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
        "dispersione_fra_emulazioni_fp32_fp64": errore_relativo(emul32, emul),
        "ortogonalizzazione_per_operazione_ok": per_op["ok"],
        "ortogonalizzazione_per_operazione": per_op,
        "prodotti_errore_max": max(v["errore_max"] for v in per_op["operazioni"].values() if v["tipo"] == "prodotto"),
        "iterate_uguali_alla_funzione": per_op["uguale_alla_fine_di_polar_express"],
        "per_iterazione_max_contro_accumulo_fp32": per_iter["max_contro_accumulo_fp32"],
        "per_iterazione_max_contro_accumulo_fp64": per_iter["max_contro_accumulo_fp64"],
        "per_iterazione_identiche_fp32": per_iter["identiche_fp32"],
        "ortogonalizzazione_contro_fp64": errore_relativo(U, esatto),
        "emulazione_contro_fp64": errore_relativo(emul, esatto),
        "coseno_U_fp64": float((U.double() * esatto).sum() / (torch.linalg.vector_norm(U.double()) * torch.linalg.vector_norm(esatto))),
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
    """Ogni stadio del confronto a ingressi uguali contro la sua tolleranza. I confronti con l'emulazione bf16 per
    intero e per iterazione (soglie bf16_emulata e bf16_per_iterazione, superate e diagnosticate: vedi TOLLERANZE) sono
    descrittivi; per Polar Express conta il confronto per operazione."""
    t = TOLLERANZE
    return {
        "momento_B": r["momento_B"] <= t["fp32"],
        "nesterov_G_tilde": r["nesterov_G_tilde"] <= t["fp32"],
        "ortogonalizzazione_per_operazione": r["ortogonalizzazione_per_operazione_ok"] and r["iterate_uguali_alla_funzione"],
        "ortogonalizzazione_contro_fp64": r["ortogonalizzazione_contro_fp64"] <= t["bf16_contro_fp64"],
        "asse": r["asse_riferimento"] == r["asse_implementazione"],
        "secondo_momento_nu": r["secondo_momento_nu"] <= t["fp32"],
        "direzione_delta": r["direzione_delta"] <= t["fp32"],
        "norma_delta_contro_norma_U": r["norma_delta_contro_norma_U"] <= t["fp32"],
        "aggiornamento": r["aggiornamento_scarto_assoluto"] <= r["aggiornamento_soglia"],
    }


ORDINE_STADI = ("momento_B", "nesterov_G_tilde", "ortogonalizzazione_per_operazione", "ortogonalizzazione_contro_fp64",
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
