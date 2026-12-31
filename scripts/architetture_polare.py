"""Traccia delle copie. I tensori interni di Polar Express sono ricostruzioni."""
import math
import os

import torch

import normuon_riferimento as N
from limite_vl import provenance as P
from limite_vl.optim import normuon


def distanza(x, e):
    """Ordine dei valori BF16 finiti, con +0 e -0 nello stesso punto."""
    def rango(t):
        i = t.bfloat16().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7fff), i)
    return (rango(x) - rango(e)).abs()


def dettaglio(op):
    x, e = op["replica"].double(), op["riferimento"].double()
    d = (x-e).abs()
    passi = distanza(x, e)
    tipo = op["tipo"]
    metrica, soglia = {"prodotto": ("errore", N.TOLLERANZE["bf16_prodotto"]),
                       "elemento": ("elementi_diversi", 0), "norma": ("ulp_max", 1.)}[tipo]
    r = {k: op[k] for k in ("k","nome","tipo","errore","elementi_diversi","ulp_max")}
    r.update(metrica=metrica, soglia=soglia, storico=op[metrica]<=soglia, forma=list(e.shape),
             scala=float(e.norm()), assoluto=float(d.norm()), passi_bf16_max=int(passi.max()),
             finiti=bool(torch.isfinite(x).all() and torch.isfinite(e).all()))
    if r["elementi_diversi"]:
        r["differenze"] = []
        for ij in (x!=e).nonzero().tolist():
            i = tuple(ij)
            a, b = float(x[i]), float(e[i])
            r["differenze"].append(dict(ij=ij, replica=a, riferimento=b, assoluto=abs(a-b),
                relativo=abs(a-b)/abs(b) if b else None, passi_bf16=int(passi[i])))
    return r


def coseno(x, y):
    den = float(x.norm()*y.norm())
    return float((x*y).sum())/den if den else None


def misura(c, w, p, traccia):
    """Fattore polare, direzione e incremento applicato. Stesso nu iniziale per i due confronti."""
    u, delta = c["U"].double(), c["delta"].double()
    ideale = N.polar_express_64(c["G_tilde"])
    d = N.riduzione_varianza(ideale,c["nu_prima"],c["beta2"])["delta"]
    upd = p.double()-w.double()
    prodotto = float(((p-w)*c["delta"]).sum())
    return dict(norma_ingresso=float(c["G_tilde"].double().norm()), norma_polare=float(u.norm()),
        norma_ideale=float(ideale.norm()), errore_polare=N.errore_relativo(u,ideale),
        coseno_polare=coseno(u,ideale), norma_direzione=float(delta.norm()), norma_direzione_ideale=float(d.norm()),
        errore_direzione=N.errore_relativo(delta,d), coseno_direzione=coseno(delta,d),
        coseno_incremento_ideale=coseno(upd,-d), prodotto=prodotto,
        segno=prodotto<0 if u.count_nonzero() else None,
        riesecuzione=torch.equal(u,traccia["riesecuzione"]),
        iterata=torch.equal(u,traccia["iterate"][-1]),
        replica=torch.equal(u,traccia["operazioni"][-1]["replica"].double()),
        storico_5=N.errore_relativo(u,ideale)<=N.TOLLERANZE["bf16_contro_fp64"])


def osserva(c, w, p, grad, g, x, y, r, traccia):
    """Mantiene il verdetto storico, anche quando il criterio descrittivo del 5% è falso."""
    r.update(gram=[p.shape[1]]*2,statistiche=y["nu"].numel())
    if not c["U"].count_nonzero():
        with N.replica(c):
            q = N.confronto_per_operazione(normuon,c["G_tilde"],traccia=traccia)
        if traccia is not None:
            traccia["nullo"] = q
        return (q["ok"] and q["uguale_alla_fine_di_polar_express"] and torch.equal(w,p)
                and not c["G_tilde"].count_nonzero() and not c["delta"].count_nonzero())
    q = N.confronto_passo(c,grad,x.get("B",torch.zeros_like(p)),y["B"],w,p,
                          g["momentum"],g["lr"],g["weight_decay"],traccia=traccia)
    r["esiti"] = N.esito_passo(q)
    r["confronto"] = q
    controlli = {k:v for k,v in r["esiti"].items() if k!="ortogonalizzazione_contro_fp64"}
    return (all(controlli.values()) and math.isfinite(q["ortogonalizzazione_contro_fp64"])
            and q["coseno_U_fp64"]>0 and float(((p-w)*c["delta"]).sum())<0)


def conserva(cartella, nome, ordine, associata, c, w, p, grad, g, x, y, r, traccia, storico):
    sito = int(nome.split(".")[1])
    operazioni = traccia["operazioni"]
    # Su questi stessi operandi, senza un altro forward, backward o aggiornamento.
    for op in operazioni:
        if op["tipo"]=="prodotto":
            a,b = op["operandi"]
            with N.replica(c):
                op.update(fp32=a.float()@b.float(), fp64=a.double()@b.double(), ripetizione=a@b)
    misure = misura(c,w,p,traccia)
    polare = {k:v for k,v in c.items() if not k.startswith("id_")}
    gruppo = {k:v for k,v in g.items() if k!="params"}
    dati = dict(nome=nome, sito=sito, ordine=ordine, associata=associata, gruppo=gruppo,
                coefficienti=normuon.POLAR_EXPRESS_COEFFS, gradiente=grad, prima=x, dopo=y,
                master_prima=w, master_dopo=p, incremento=p-w, polare=polare, ricostruzione=traccia)
    file = cartella/f"sito-{sito}.pt"
    with file.open("xb") as f:
        torch.save(dati,f)
        f.flush()
        os.fsync(f.fileno())
    # I confronti scalari sui valori BF16 salvati non dipendono dalla GPU.
    su_cpu = torch.load(file,map_location="cpu",weights_only=True)
    ops = [dettaglio(a) for a in su_cpu["ricostruzione"]["operazioni"]]
    return dict(nome=nome, sito=sito, ordine=ordine, associata=associata, gruppo=gruppo,
                dtype=str(p.dtype), forma=list(p.shape), gradiente_presente=True, storico=storico,
                stessa_uscita=c["stessa_uscita"], prima=int(x.get("step",0)), misure=misure,
                confronto=r, nullo=traccia.get("nullo"), operazioni=ops, file=P.file_entry(file))


def pubblica(cartella, registro):
    def serializza(x):
        if isinstance(x,dict):
            return {k:serializza(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):
            return [serializza(v) for v in x]
        return str(x) if isinstance(x,float) and not math.isfinite(x) else x
    P.write_new_json(cartella/"verifica.json",serializza(registro))
    print("traccia",P.file_entry(cartella/"verifica.json"),flush=True)
