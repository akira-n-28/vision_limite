"""Specifiche prospettiche. Nessuna destinazione o autorizzazione di training."""
import json
from pathlib import Path

from . import calibrazione as C, memoria as M, provenance as P

PRECOCI = ("C3", "Diretto", "M0", "Mxy", "Mg", "Mxyg")
VIE = PRECOCI + ("Mxyg-B", "Mxyg-C")
FASI = {"A": (1,8192), "B": (1,256), "C": (257,2048)}
SEME_A, SEME_BC, SVILUPPO = 2026123103, 2026122903, 2026123102
PIANO_BC = "43b51a6a1693390f4e59660cd15372bb6653ebcdd5e2836727d330e7d0e58b71"
VISTE = "57586d865dde52a288cf7a8320d18d7367ba9485cb0c7609b99fa5c25836485f"
RADICE = "architetture-tecnica-ac79484"


def via(v):
    if v not in VIE:
        raise ValueError("variante")
    return "memoria" if v in M.VARIANTI else v.lower()


def genitore(v, fase):
    base = via(v)
    if fase not in FASI or (v not in PRECOCI and fase < v[-1]):
        raise ValueError("tratto inesistente")
    if fase == "A":
        return dict(via=base, job="33551", passo=0)
    origine = "M0" if v.endswith("-"+fase) else v
    prima = "A" if fase == "B" else "B"
    return dict(via=base, variante=origine, fase=prima, passo=FASI[prima][1],
                contenuto="collegamenti" if fase=="B" else "completo")


def specifica(v, fase):
    base = via(v)
    parent = genitore(v, fase)
    nome, digest, _ = C.ORIGINI[base]
    file = Path(__file__).resolve().parents[2]/"config/runs"/(nome+".json")
    if P.sha256_file(file) != digest:
        raise ValueError("ricetta di riferimento")
    ref = json.loads(file.read_bytes())
    m, a = ref["modello"], ref["addestramento"]
    ini = m.pop("adapter_iniziale")
    if fase == "A":
        parent.update(percorso="${OUTPUT_ROOT}/iniziali/mv-ini-"+base+"-33551", sha256=ini["sha256"])
    m.update(variante=v)
    nm = a["ottimizzatore"]["normuon"]
    if base == "memoria":
        xy, gate = M.VARIANTI[v]
        m.update(coordinate_chiavi=xy, gate_dinamico=gate)
        if xy:
            nm["tensori"] = [t for t in nm["tensori"] if not t.startswith("readers.")]
            nm["tensori"].extend(f"readers.{s}.{x}.weight" for s in M.SITI for x in "qkvou")
    M.opzioni(m)
    a.update(contratto="continuazioni-v2", loss="chunked_ce", checkpoint_ogni_passi=0,
             diagnostica_tensori_ogni_passi=0, basi={}, salvataggi=[2048,4096,8192])
    if fase == "A":
        piano = dict(modo="allineamento-v2", seme=SEME_A, passi=8192, warmup=410)
    else:
        piano = dict(modo="replay-33918", seme=SEME_BC, passi=2048, warmup=102,
                     sha256=PIANO_BC, manifesto=VISTE, micro=[[0,6],[1,7],[2,3],[4,5]])
        nm.update(lr=.0006)
        a.update(lr=.00005, warmup_passi=102, esempi_per_microbatch=2,
                 salvataggi=[256] if fase=="B" else [1024,2048],
                 basi=dict(violetto=[1e-5,2048], siglip2=[2e-6,1792]))
    piano.update(epoche=1, esempi_per_passo=8, esempi_per_riga=1)
    return dict(formato="prospetto-ac79484/1", attivo=False, via=base, variante=v, tratto=fase,
                intervallo=list(FASI[fase]), genitore=parent, modello=m, addestramento=a, piano=piano,
                numerica=dict(determinismo=True, warn_only=False, soglie=C.SOGLIE.copy(),
                              calendario=C.LUNGO.copy() if fase!="A" else
                              dict(totale=8192, comuni=410, bivio=8192, torre=0)))


def valida(r):
    if json.dumps(r,sort_keys=True)!=json.dumps(specifica(r["variante"],r["tratto"]),sort_keys=True):
        raise ValueError("specifica, piano o genitore diversi")
    return r


def prospetti():
    return [specifica(v,f) for f in FASI for v in VIE if v in PRECOCI or f>=v[-1]]
