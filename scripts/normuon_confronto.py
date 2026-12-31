"""Confronto offline su tensori, senza modello. Le alternative restano locali alla prova."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from itertools import permutations
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
from time import perf_counter
from unittest.mock import patch

import torch

import architetture_polare as S
import normuon_riferimento as N
from limite_vl import provenance as P
from limite_vl.optim import normuon as M

CONFIG = Path("config/normuon_confronto.json")
COD = json.loads(CONFIG.read_bytes())
MODI = ("storico", "riduzioni", "quadrato")
SITI = (3, 15, 27, 39)
MAT = torch.backends.cuda.matmul
ROOT = Path("/home/lebone/vision_limite/outputs/recupero-c3")


def esigi(ok, motivo):
    if not ok:
        raise ValueError(motivo)


def autenticato(f, firma):
    esigi(f.resolve() == f and P.sha256_file(f) == firma, str(f))
    return json.loads(f.read_bytes())


def originale(d, files, nome):
    p = d / nome
    esigi(p.resolve() == p and dict(P.file_entry(p), path=str(ROOT/d.name/nome)) == files[nome], nome)
    return p


def catture(root, device):
    # Prima le firme di TUTTI i file, poi deserializzazione ristretta.
    d = root/"34007"
    stop = autenticato(d/"arresto.json", COD["arresto"])
    esigi(stop["caso"] == "Mxy" and stop["ritorno"] == 1 and stop["conto"]["passi"] == 2, "arresto")
    files = stop["files"]
    paths = {k: originale(d, files, k) for k in files}
    avvio = json.loads(paths["avvio.json"].read_bytes())
    esigi(avvio["sha"] == COD["sha_34007"] and avvio["job"] == d.name and
          avvio["precedenti"] == {"34006": COD["indice_34006"]}, "catena 34007")
    manifest = {}
    for passo in (1, 2):
        v = json.loads(paths[f"polare-{passo}/verifica.json"].read_bytes())
        esigi(len(v["siti"]) == 4 and not v["assenti"], "chiamate")
        for r in v["siti"]:
            i = r["sito"]
            k = f"polare-{passo}/sito-{i}.pt"
            esigi(i in SITI and r["nome"] == v["chiamate"][r["ordine"]] == f"readers.{i}.u.weight"
                  and r["associata"] and r["stessa_uscita"] and r["gradiente_presente"]
                  and r["prima"] == passo-1 and r["file"] == files[k]
                  and r["storico"] == (passo == 1), k)
            manifest[passo, i] = paths[k], r
    esigi(len(manifest) == 8, "completezza")
    risultati = []
    for (passo, i), (p, r) in sorted(manifest.items()):
        z = torch.load(p, map_location=device, weights_only=True)
        esigi(all(z[k] == r[k] for k in ("nome", "ordine", "associata", "sito", "gruppo"))
              and z["coefficienti"] == N.COEFFICIENTI == M.POLAR_EXPRESS_COEFFS
              and z["dopo"]["step"] == passo and z["gradiente"].shape == (256, 10)
              and bool(z["gradiente"].count_nonzero()) == (passo == 2)
              and z["polare"]["r"] == 1 and z["polare"]["stessa_uscita"]
              and torch.equal(z["master_dopo"]-z["master_prima"], z["incremento"]), str(p))
        risultati.append(z)
    return risultati


def inventari(root):
    d = root/"34006"
    ix = autenticato(d/"indice.json", COD["indice_34006"])
    esigi(ix["ok"] and ix["sha"] == COD["sha_34007"] and sum(COD["passi_pesi"].values()) == 65280, "origine")
    pesi = {}
    for v in COD["passi_pesi"]:
        p = originale(d, ix["files"], "inventario-"+v+".json")
        inv = json.loads(p.read_bytes())["collegamenti"]
        c = Counter(tuple(x["forma"]) for x in inv.values() if x["gruppo"] == "normuon")
        pesi[v] = [c[tuple(f)] for f in COD["forme"]]
        atteso = {"C3": [0,0,2,1,2,1], "Diretto": [0,0,0,1,0,1]}.get(v, [4*int("xy" in v),8,8,1,0,1])
        esigi(pesi[v] == atteso and sum(pesi[v]) == c.total(), "forme "+v)
    return pesi


def stato():
    return (MAT.allow_bf16_reduced_precision_reduction, MAT.allow_bf16_reduced_precision_reduction_split_k)


@contextmanager
def riduzioni():
    prima = stato()
    try:
        MAT.allow_bf16_reduced_precision_reduction = (False, prima[1])
        yield
    finally:
        MAT.allow_bf16_reduced_precision_reduction = prima


def contesto(modo):
    return riduzioni() if modo == "riduzioni" else nullcontext()


def quadrato(a):
    # Lo step e la prova girano fuori autocast e con TF32 escluso.
    b = a.float()
    return (b @ b).to(a.dtype)


def esplicito(g):
    x = g.to(torch.bfloat16)
    x = x / (1.02 * x.norm() + 1e-6)
    m, n = x.shape
    for a, b, c in M.POLAR_EXPRESS_COEFFS:
        if m > n:
            A = x.mT @ x
            x = a * x + x @ (b * A + c * quadrato(A))
        else:
            A = x @ x.mT
            x = a * x + (b * A + c * quadrato(A)) @ x
    return x.float()


def condizioni():
    return dict(allow_bf16_reduced_precision_reduction=stato()[0],
                allow_bf16_reduced_precision_reduction_split_k=stato()[1],
                tf32=MAT.allow_tf32, precisione=torch.get_float32_matmul_precision(),
                autocast=torch.is_autocast_enabled("cuda"), determinismo=torch.are_deterministic_algorithms_enabled(),
                avvisi=torch.is_deterministic_algorithms_warn_only_enabled(),
                workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def ambiente():
    a = condizioni()
    esigi(not a["tf32"] and not a["autocast"] and a["precisione"] == "highest" and
          a["determinismo"] and not a["avvisi"] and a["workspace"] == ":4096:8" and
          torch.__version__ == "2.11.0+cu129" and torch.version.cuda == "12.9" and
          torch.cuda.get_device_name() == "NVIDIA H100 NVL", "ambiente numerico")
    a.update(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
             driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                            text=True).splitlines())
    return a


def cella(y):
    # BF16 normali del campione, inclusi i risultati nulli per cancellazione.
    x = torch.tensor(y, dtype=torch.bfloat16)
    return tuple((float(x)+float(torch.nextafter(x, torch.full_like(x, s))))/2 for s in (-math.inf, math.inf))


def puntuale(op, y, fp32):
    """Verifica indipendente delle 10 somme per riga. FP64 e BF16 salvati sono verificati, non assunti."""
    a, b = [v.cpu().double() for v in op["operandi"]]
    e, storico, ampio, largo = [op[k].cpu() for k in ("riferimento", "replica", "fp64", "fp32")]
    y, fp32 = y.cpu(), fp32.cpu()
    esigi(a.equal(b) and a.equal(a.T) and e.equal(largo.bfloat16().double()), "operandi")
    righe = []
    for i in range(10):
        for j in range(10):
            t = a[i]*b[:, j]
            den = max(v.as_integer_ratio()[1] for v in t.tolist())
            u = [int(x*den) for x in t.tolist()]
            m = sum(map(abs, u))
            esigi(m.bit_length() <= 53 and den <= 2**126 and all(abs(v).bit_length() <= 24
                  for v in (int(x.as_integer_ratio()[0]) for x in t.tolist())), "griglia")
            s = sum(u)/den
            ref, v = float(e[i,j]), float(y[i,j])
            lo, hi = cella(ref)
            esigi(s == float(ampio[i,j]) and (lo < s < hi or
                  (s in (lo,hi) and not int(e[i,j].bfloat16().view(torch.int16)) % 2)), "esatto BF16")
            r = float(Fraction(m*9, den*(2**23-9)))
            l, h = cella(v)
            dist = max(0., l-s, s-h)
            f = float(fp32[i,j])
            esigi(abs(f-s) <= r and float(fp32[i,j].bfloat16()) == ref, "matmul FP32")
            righe.append(dict(i=i, j=j, esatto=s, bf16=ref, fp32=f, osservato=v, storico=float(storico[i,j]),
                              errore=v-ref, distanza=dist, raggio=r, incompatibile=dist>r,
                              parziali_esatte=(m//(math.gcd(*u) & -math.gcd(*u))).bit_length() <= 24))
    return righe


def fissi(dati, modo):
    risultati = []
    for z in dati[4:]:
        for op in z["ricostruzione"]["operazioni"]:
            if op["nome"] != "A @ A":
                continue
            a = op["operandi"][0]
            prod = quadrato if modo == "quadrato" else lambda x: x @ x
            y, fp = prod(a), a.float()
            fp = fp @ fp
            righe = puntuale(op, y, fp)
            diff = (y.double()-op["riferimento"]).norm()
            err = float(diff/op["riferimento"].norm())
            r = dict(sito=z["sito"], k=op["k"], stride=list(a.stride()), offset=a.storage_offset(),
                     allineamento=a.data_ptr()%256, dtype=str(a.dtype), elementi=righe, errore=err,
                     assoluto=float(diff), uguale_34007=y.equal(op["replica"]), ripetibile=y.equal(prod(a)),
                     fp32_34007=fp.equal(op["fp32"]), rispetto_fp32=N.errore_relativo(y,fp.bfloat16()),
                     incompatibili=sum(x["incompatibile"] for x in righe))
            if r["sito"] == 15 and r["k"] == 1:
                falso = y.clone()
                falso[0,0] *= 2
                r["controprova"] = dict(errore=N.errore_relativo(falso,op["riferimento"]),
                                        cella=puntuale(op, falso, fp)[0])
                esigi(r["controprova"]["errore"] > N.TOLLERANZE["bf16_prodotto"] and
                      r["controprova"]["cella"]["incompatibile"], "controprova")
            risultati.append(r)
    esigi(len(risultati) == 20, "quadrati")
    return risultati


def passo(z, opzioni=None):
    """Solo master isolato ricostruito dal file. Nessuna copia di modello."""
    p = z["master_prima"].clone()
    gruppo = z["gruppo"]
    opt = M.NorMuon([dict(gruppo, params=[p])], **(opzioni or {}))
    if z["prima"]:
        opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k,v in z["prima"].items()}
    p.grad = z["gradiente"].clone()
    with N.Cattura(M).attiva() as spy:
        opt.step()
    c, = spy.chiamate
    y = opt.state[p]
    esigi(c["stessa_uscita"] and c["id_nu"] == id(y["nu"]) and y["step"] == z["dopo"]["step"]
          and c["r"] == 1 and c["nu_dopo"].shape == (256,) and c["nu_dopo"].dtype == torch.float32
          and c["nu_prima"].equal(z["polare"]["nu_prima"]) and c["nu_dopo"].equal(y["nu"])
          and y["B"].equal(z["dopo"]["B"]) and c["G_tilde"].equal(z["polare"]["G_tilde"]), "associazione")
    return p, y, c


def controlla_passo(z, modo, opzioni=None):
    p, y, c = passo(z, opzioni)
    p2, _, c2 = passo(z, opzioni)
    w, grad, g = z["master_prima"], z["gradiente"], z["gruppo"]
    t = {}
    kw = dict(traccia=t, quadrato=quadrato if modo == "quadrato" else None)
    if y["step"] == 1:
        q = N.confronto_per_operazione(M, c["G_tilde"], **kw)
        esiti = dict(operazioni=q["ok"], zero=p.equal(w) and not any(
            x.count_nonzero() for x in (grad, y["B"], y["nu"], c["delta"], c["U"], c["G_tilde"])))
        confronto = q
    else:
        confronto = N.confronto_passo(c, grad, z["prima"]["B"], y["B"], w, p, g["momentum"], g["lr"],
                                       g["weight_decay"], **kw)
        esiti = N.esito_passo(confronto)
        esiti.pop("ortogonalizzazione_contro_fp64")
        esiti["verso"] = confronto["coseno_U_fp64"] > 0 and float(((p-w)*c["delta"]).sum()) < 0
    misure = S.misura(c, w, p, t)
    h = z["ricostruzione"]
    uguali = {k: c[k].equal(z["polare"][k]) for k in ("U","delta","nu_dopo")}
    uguali["incremento"] = (p-w).equal(z["incremento"])
    esiti.update(ripetizione=p.equal(p2) and all(c[k].equal(c2[k]) for k in ("U","delta","nu_dopo")),
                 estremi=all(misure[k] for k in ("riesecuzione","iterata","replica")),
                 incremento=w.clone().sub_(c["delta"], alpha=g["lr"]).equal(p))
    ops = []
    for a,b in zip(t["operazioni"], h["operazioni"], strict=True):
        ops.append(dict(S.dettaglio(a), identica_34007=a["replica"].equal(b["replica"])))
    return dict(passo=y["step"], sito=z["sito"], esiti=esiti, ok=all(esiti.values()), misure=misure,
                confronto=confronto, operazioni=ops, identici_34007=uguali,
                distanze_34007={k:N.errore_relativo(c[k], z["polare"][k]) for k in ("U","delta","nu_dopo")},
                scarto_incremento=N.errore_relativo(p-w,z["incremento"]),
                scarti_X=[N.errore_relativo(a,b) for a,b in zip(t["iterate"],h["iterate"],strict=True)])


def contatori(device):
    a, b = [torch.zeros(256,10,device=device) for _ in range(2)]
    opt = M.NorMuon([a, b])
    a.grad = torch.zeros_like(a)
    opt.step()
    esigi(b not in opt.state and opt.state[a]["step"] == 1 and not a.count_nonzero(), "gradiente assente")
    b.grad = torch.full_like(b, 1e-12)
    opt.step()
    esigi(opt.state[a]["step"] == 2 and opt.state[b]["step"] == 1 and not a.count_nonzero()
          and b.count_nonzero() and torch.isfinite(b).all(), "quasi nullo")
    return [opt.state[x]["step"] for x in (a,b)]


def fixture(forma, i, device, rango_uno=False):
    rng = torch.Generator(device=device).manual_seed(COD["training"]+i)
    x = torch.randn(forma, generator=rng, device=device)*1e-3
    if rango_uno:
        x = x[:, :1].expand_as(x).contiguous()
    return x


def generale(x, modo):
    # Le forme grandi non lasciano tracce di attivazioni sul disco.
    q = N.confronto_per_operazione(M,x,quadrato=quadrato if modo=="quadrato" else None)
    u = M.polar_express(x)
    e = N.polar_express_64(x)
    r = dict(forma=list(x.shape), operazioni=q, errore=N.errore_relativo(u,e), coseno=S.coseno(u.double(),e),
             ripetibile=u.equal(M.polar_express(x)), norma=float(x.double().norm()))
    r["ok"] = (q["ok"] and q["uguale_alla_fine_di_polar_express"] and r["ripetibile"]
               and math.isfinite(r["errore"]) and r["coseno"] > 0)
    return r


def verifica(dati, modo, forme):
    prima = condizioni()
    dispositivo = dati[0]["gradiente"].device
    try:
        with contesto(modo):
            raise ArithmeticError("controprova")
    except ArithmeticError:
        esigi(condizioni() == prima, "ripristino su eccezione")
    with contesto(modo), patch.object(M, "polar_express", esplicito if modo=="quadrato" else M.polar_express):
        durante = condizioni()
        atteso = dict(prima)
        if modo == "riduzioni":
            atteso.update(allow_bf16_reduced_precision_reduction=False)
        esigi(durante == atteso, "flag")
        controlli = fissi(dati, modo)
        passi = [controlla_passo(z, modo) for z in dati]
        ind = contatori(dispositivo)
        prove = [generale(fixture(f, i, dispositivo), modo) for i,f in enumerate(forme)]
        prove.append(dict(generale(fixture((256,10),0,dispositivo, True),modo), rango=1))
    esigi(condizioni() == prima, "ripristino")
    negativi = sum(x["incompatibili"] for x in controlli)
    certi = sum(t["incompatibile"] and t["parziali_esatte"] for r in controlli for t in r["elementi"])
    quadrati_ok = all(r["ripetibile"] and r["errore"] <= N.TOLLERANZE["bf16_prodotto"] for r in controlli)
    storico = (negativi == 499 and certi == 261 and
               all(r["ripetibile"] and r["uguale_34007"] and r["errore"]>1e-3 for r in controlli)
               and all(all(p["identici_34007"].values()) and all(o["identica_34007"] for o in p["operazioni"])
                       and all(v for k,v in p["esiti"].items() if k != "ortogonalizzazione_per_operazione")
                       and [o["nome"] for o in p["operazioni"] if not o["storico"]] == ["A @ A"]*(5*(p["passo"]-1))
                       and p["ok"] == (p["passo"]==1) for p in passi))
    idoneo = (modo!="storico" and not negativi and quadrati_ok and all(p["ok"] for p in passi+prove))
    return dict(modo=modo, idoneo=idoneo, storico_riprodotto=storico, incompatibili=negativi,
                parziali_esatte_incompatibili=certi, quadrati=controlli, ricorsioni=passi,
                contatori=ind, prima=prima, durante=durante, dopo=condizioni(), fixture=prove)


def sintesi(xs):
    a,_,b = quantiles(xs,n=4,method="inclusive")
    return dict(mediana=median(xs), q1=a, q3=b, iqr=b-a, positivi=sum(x>0 for x in xs))


def aggrega(campioni, pesi):
    def somma(xs):
        return [sum(t) for t in zip(*xs,strict=True)]
    def dettagli(misure):
        x = {k: m for k,m in misure.items()}
        for i,k in enumerate(MODI):
            for j in MODI[:i]:
                x[k+"-"+j] = [a-b for a,b in zip(x[k],x[j],strict=True)]
        return {k:dict(sintesi(v), grezzi=v) for k,v in x.items()}
    forme = [dettagli(m) for m in campioni]
    vie = {}
    for v, pesi_via in pesi.items():
        vie[v] = dettagli({k:somma([[p*x for x in a[k]] for a,p in zip(campioni,pesi_via,strict=True)])
                           for k in MODI})
    totali = dettagli({k:somma([[COD["passi_pesi"][v]*x/1000 for x in vie[v][k]["grezzi"]] for v in pesi])
                        for k in MODI})
    return dict(forme_ms=forme, vie_ms=vie, totali_s=totali)


def costi(pesi):
    cuda = torch.cuda
    n = COD["ripetizioni"]
    ordini = list(permutations(MODI)) * (n//6)
    esigi(len(ordini)==n, "ordine")
    crono = {k: [dict() for _ in COD["forme"]] for k in ("eventi","parete")}
    picchi = []
    for i,forma in enumerate(COD["forme"]):
        x = fixture(forma,i,"cuda")
        volte = COD["chiamate"][i]
        coppie = [(cuda.Event(enable_timing=True),cuda.Event(enable_timing=True)) for _ in range(n*3)]
        for a,b in coppie:
            a.record()
            b.record()
        for modo in MODI:
            pe = esplicito if modo=="quadrato" else M.polar_express
            for serie in crono.values():
                serie[i][modo] = []
            cuda.synchronize()
            cuda.empty_cache()
            cuda.reset_peak_memory_stats()
            base = [cuda.memory_allocated(),cuda.memory_reserved()]
            with contesto(modo):
                for _ in range(COD["riscaldamento"]):
                    pe(x)
            cuda.synchronize()
            picchi.append(dict(forma=forma, modo=modo, base=base, allocato=cuda.max_memory_allocated(),
                               riservato=cuda.max_memory_reserved()))
        for j,ordine in enumerate(ordini):
            for k,modo in enumerate(ordine):
                pe = esplicito if modo=="quadrato" else M.polar_express
                a,b = coppie[3*j+k]
                with contesto(modo):
                    cuda.synchronize()
                    t0 = perf_counter()
                    a.record()
                    for _ in range(volte):
                        pe(x)
                    b.record()
                    cuda.synchronize()
                    wall = perf_counter()-t0
                crono["eventi"][i][modo].append(a.elapsed_time(b)/volte)
                crono["parete"][i][modo].append(wall*1000/volte)
        del x
    # Una sola coppia di modifiche al flag per step di NorMuon, esterna alla finestra PE.
    gestione = []
    for _ in ordini:
        t = perf_counter()
        for _ in range(1000):
            with riduzioni():
                pass
        gestione.append((perf_counter()-t)*1000/1000)
    flag = dict(sintesi(gestione), grezzi_ms=gestione, passi=sum(COD["passi_pesi"].values()))
    return dict(ordini=ordini, flag=flag, picchi=picchi, pesi=pesi,
                **{k:aggrega(a,pesi) for k,a in crono.items()})


def main():
    import continuazioni_job as J
    import replay_job as R
    t0 = perf_counter()
    torch.use_deterministic_algorithms(True,warn_only=False)
    links, risorse = J.guardia(copie=COD)
    env = os.environ
    out = ROOT/env["SLURM_JOB_ID"]
    esigi(not links and out.resolve() == out and os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize > 4*2**30,
          "destinazione")
    out.mkdir()
    info = dict(job=out.name, op=env["SLURM_JOB_NAME"], sha=env["C3_SHA"], albero=env["R2_TREE"],
                precedenti=links, slurm=risorse, piano=P.sha256_file(CONFIG), ledger=COD["ledger"],
                origine=COD["arresto"], passi=0)
    P.write_new_json(out/"avvio.json",info)
    P.write_new_json(out/"protocollo.json",COD)
    P.write_new_json(out/"ambiente.json",dict(R.ambiente(True), matmul=ambiente()))
    pesi = inventari(ROOT)
    dati = catture(ROOT,"cuda")
    stats = {}
    prima = condizioni()
    for modo in MODI:
        r = verifica(dati,modo,COD["forme"])
        P.write_new_json(out/(modo+".json"),r)
        stats[modo] = {k:r[k] for k in ("idoneo","storico_riprodotto","incompatibili","parziali_esatte_incompatibili")}
        print(modo,stats[modo],flush=True)
        if modo=="storico":
            esigi(r["storico_riprodotto"], "controllo storico")
    del dati
    P.write_new_json(out/"costi.json",costi(pesi))
    esigi(prima == condizioni() and J.guardia(copie=COD) == (links,risorse), "mutazione")
    files = J.J.prodotti(out)
    esigi(sum(x["bytes"] for x in files.values())<2**28, "spazio")
    P.write_new_json(out/"indice.json",dict(info,ok=True, confronto_valido=True, stats=stats, files=files,
                                            secondi=perf_counter()-t0))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__ == "__main__":
    main()
