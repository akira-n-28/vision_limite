"""Diagnosi offline 4a4cb8b. Ingressi chiusi, nessuna ripresa del trainer."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
import time

import torch

import memoria_cpu as A
import memoria_gpu as G
from memoria_cpu import P, T, esigi, leggi_json

LEDGER = "5fd3842f91a62e20b304d60bfc4b4d58aa4bbcafecd22e85f2d2c51dda997967"
GPU = "b10be72b8791124bd3b5da74e4b3ebbf1ae866ac"
CATENA = {
    "33551": ("mv-pre", A.BASE_CPU, A.CPU_OK["33551"]),
    "33552": ("mv-cpu", A.BASE_CPU, A.CPU_OK["33552"]),
    "33564": ("mv-cache", A.CACHE_SHA, A.CACHE_IDX),
    "33565": ("mv-c3", GPU, "dfa6a16dc8d94246b5984dc022add75c9079f7b017f0c79121fda74f3045ef00"),
    "33566": ("mv-diretto", GPU, "84e8809f03a7250314bd0a54db28ebb1f7d350042e445e52207c23a6b5e571b8"),
    "33567": ("mv-memoria", GPU, "5bf424c5b25c0462bef2201255baa194efc5b58d01b6057027657aef23608634"),
}
STREAM = {
    "compatta": "45c508a78f291c13704f037396d2b2775e8d42779a6b901cacd0ed47a3b1b3cb",
    "esplicita": "3834a91379096b74fa6d8e38b35733452be8ca68888d62c0145f53f4675d1db5",
}
OPERAZIONI = ("mv-ingressi", "mv-segnale", "mv-percorsi")


def autentica(root):
    links = {}
    A.assenti()
    for j, (op, sha, digest) in CATENA.items():
        path = root/j/"indice.json"
        esigi(path.resolve() == path and P.sha256_file(path) == digest, "indice "+j)
        idx = leggi_json(path)
        esigi((idx["job"], idx["op"], idx["sha"], idx["precedenti"]) == (j, op, sha, links)
              and idx["ok"] is True, "catena "+j)
        if j not in ("33565", "33566"):  # di questi due servono solo i collegamenti
            for name in idx["files"]:
                p = root/j/name
                esigi(p.resolve() == p and p.is_relative_to(root/j), "percorso prodotto")
            esigi(A.controlla_job(root, j, op, sha) == digest, "prodotti "+j)
        links[j] = digest
    for sup, digest in STREAM.items():
        name = "tecnico-"+sup+".bin"
        esigi(idx["files"][name] == dict(path=str(root/"33567"/name), bytes=246631707,
                                         sha256=digest), "stream "+sup)
    A.sorgenti(root)
    A.controlla_prep(root/"33551")
    crit = leggi_json(root/"33552/criteri.json")
    esigi(crit["origine"] == leggi_json(root/"33551/origine.json") and
          crit["origine"]["piano"] == A.D.PIANO, "origine")
    return links, crit


class Registro:
    def __init__(self, out):
        self.out = out
        self.n = dict(prefill=0, pieni=0, repliche=0, decode=0, backward=0, lettori_locali=0,
                      encoder_isolati=0, update=0, generazioni=0)
        self.lotti = []

    def prenota(self, *, prefill=0, pieni=0, repliche=0, decode=0, lotto=None, lettori=0, encoder=0):
        esigi(decode in (0, 16) and self.n["decode"]+decode <= 512, "limite decode")
        if lotto is not None:
            esigi(lotto in (1067, 6290) and lotto not in self.lotti, "lotto vietato o ripetuto")
            self.lotti.append(lotto)
        for k, v in dict(prefill=prefill, pieni=pieni, repliche=repliche, decode=decode,
                         backward=int(lotto is not None), lettori_locali=lettori, encoder_isolati=encoder).items():
            esigi(v >= 0, "conteggio")
            self.n[k] += v
        P.replace_json(self.out/"contatori.json", dict(self.n, lotti=self.lotti))


@contextmanager
def iniziale(root, via, sup):
    path = root/"33551"/(via+"-"+sup+".json")
    crit = leggi_json(root/"33552/criteri.json")
    esigi(P.file_entry(path) == crit["bozze"][path.stem], "ricetta")
    r, cfg, _ = T.carica_ricetta(path)
    folder = A.ricetta.percorsi(r)["adapter_iniziale"]
    T.verifica_inizializzazione(cfg, folder)
    m, proc, info = T.modello_reale(cfg, "cuda", adapter=folder)
    try:
        hist = leggi_json(root/"33567/modello.json")
        esigi(G.congelate(m) == hist["basi"] and m.language_model.head_precision_mode == "oracle_exact"
              and m.projector_matmul == "bf16" and cfg["vision_precision"] == "bf16", "basi o precisione")
        sha = G.impronta(m)
        if via == "memoria":
            esigi(sha == hist["adapter"] and all(r.alpha.item() == 0 for r in m.readers.values()),
                  "Memoria iniziale")
        print(path.stem, sha, hist["basi"], info["precisione"], flush=True)
        yield m, proc, cfg
        esigi(sha == G.impronta(m) and G.congelate(m) == hist["basi"], "mutazione modello")
    finally:
        m.remove_hooks()


def controllo(sha, ids, root):
    A.guardia.verifica(sha, ids)
    base = A.guardia.git("show", "HEAD:runs/ledger.tsv")
    esigi(hashlib.sha256(base).hexdigest() == LEDGER, "ledger di partenza")
    righe = Path("runs/ledger.tsv").read_bytes()[len(base):].decode().splitlines()
    links = {}
    for i, j in enumerate(ids):
        op = OPERAZIONI[i]
        nota = " ".join(["recupero C3", sha, "scripts/diagnosi_memoria.py", op, str(root/j),
                         *ids[:i], "(uscita 0)"])
        esigi(righe[i].split("\t")[1:] == [j, op, "ok", nota], "ledger diagnosi")
        idx = leggi_json(root/j/"indice.json")
        esigi(idx["precedenti"] == links and idx["storico"] == {k:v[2] for k,v in CATENA.items()},
              "dipendenze")
        links[j] = A.controlla_job(root, j, op, sha)
    return links


def main(op, out, ids):
    import segnale_memoria as S
    env = os.environ
    root = out.parent
    sha = env["C3_SHA"]
    start = time.monotonic()
    esigi(len(ids) == OPERAZIONI.index(op) and all(j.isdecimal() for j in ids)
          and len(set(ids)) == len(ids), "dipendenze")
    esigi(out == Path("/home/lebone/vision_limite/outputs/recupero-c3")/env["SLURM_JOB_ID"]
          and env["SLURM_JOB_NAME"] == op and env["SEED"] == "20261225", "destinazione")
    esigi(bool(env.get("SLURM_JOB_GPUS")) == bool(ids), "risorse")
    if ids:
        esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
        print(A.caricamento.gpu())
    torch.manual_seed(0)
    print(sys.executable, sys.version, torch.__version__, torch.version.cuda, A.L.D.pilota.versioni_librerie())
    links = controllo(sha, ids, root)
    out.mkdir()
    storico, crit = autentica(root)
    lotti = A.lotti_tecnici(root)
    A.guardie(lotti, crit["origine"]["tecnici"], A.leggi(root/"33487/metadati.jsonl")[0])
    proc = A.caricamento.processore("siglip2", list(A.memoria.SITI))
    piano, _ = S.contrasti(root, proc, lotti)
    P.write_new_json(out/"ingressi.json", piano)
    if ids:
        esigi(piano == leggi_json(root/ids[0]/"ingressi.json"), "contrasti CPU")
    registro = Registro(out)
    if op == "mv-segnale":
        S.misura(root, out, lotti, piano, registro)
    elif op == "mv-percorsi":
        import memoria_cache
        memoria_cache.diagnosi(root, out, lotti, registro)
    esigi(autentica(root) == (storico, crit) and controllo(sha, ids, root) == links, "originali")
    esigi(S.contrasti(root, proc, A.lotti_tecnici(root))[0] == piano, "originali PNG")
    files = {f.name:P.file_entry(f) for f in sorted(out.iterdir()) if f.is_file()}
    P.write_new_json(out/"indice.json", dict(job=out.name, op=op, sha=sha, ok=True, storico=storico,
                     precedenti=links, secondi=time.monotonic()-start, files=files))
    print("indice", out, P.sha256_file(out/"indice.json"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
