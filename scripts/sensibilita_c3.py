"""Percorso comune di inferenza e rilettura della sensibilità alle premesse."""
import os
import sys
import time
from pathlib import Path

import torch

import sensibilita_piano as D
import sensibilita_misure as M
from sensibilita_piano import F, G, OUT, P, S, T, esigi, impronta, leggi, scrivi


def leggi_piano(pre):
    idx = F.indice_job(pre)
    root = OUT/pre
    piano = leggi(root/"piano.jsonl")
    esigi(idx["matrice"] == D.MATRICE and idx["piano"] == impronta(piano) and
          impronta(idx["pesi"]) == D.PESI and idx["template"] == F.TEMPLATE, "piano CPU")
    S.copertura(piano)
    return (idx, piano, *(F.H.leggi(root/(nome+".json"))
                         for nome in ("visibili","immagini","ingressi","sonde")))


def verifica_pesi(lm, model, rep, ck):
    p = F.controlla(lm,model,rep,ck)
    if model is not None:
        esigi(p["vision"] == D.VISION, "encoder")
        attesi = F.U.load_file(str(Path(ck["percorso"])/"vl_adapter.safetensors"))
        eff = model.adapter_state_dict()
        esigi(len(eff) == 19 and eff.keys() == attesi.keys() and all(
            t.dtype == torch.float32 and torch.equal(t.cpu(),attesi[n]) for n,t in eff.items()), "19 tensori")
    return dict(p, modello=F.trainer.impronta_sintetica(F.trainer.impronta(model if model is not None else lm)))


def parametri(pre, v, ck, prima, piano):
    return dict(pre=pre, blocco=v, checkpoint=ck, sha=os.environ["C3_SHA"], prima=prima,
                template=F.TEMPLATE, piano=impronta(piano), indice=P.sha256_file(OUT/pre/"indice.json"))


def ingresso(proc, a, vis, png, info, xx):
    b,x = D.codifica(proc,a,vis,png,info)
    esigi(xx[a["ingresso"]] == x and impronta(x) == a["ingresso"], "ingresso congelato")
    return {k:v.to("cuda") for k,v in b.items()}


def certifica(r, a, xx, ss, ck, tok, archivio):
    x,t = xx[a["ingresso"]], ss[a["sonda"]]
    esigi(r["richiesta"] == a and S.identita(a,x,ck,F.TEMPLATE,t) == a["identita"], "identità fisica")
    if a["riuso"] is None:
        M.valida(r,a,x,t,tok)
    else:
        origine = archivio[a["riuso"]]
        esigi(S.rinvio(a,origine["richiesta"]) == a["riuso"] and
              r == dict(job=r["job"], richiesta=a, riferimento=impronta(origine)), "rinvio")
    archivio[a["ordine"]] = r


@torch.no_grad()
def genera(out, pre, v, ripresa="0"):
    t0 = time.monotonic()
    idx, piano, vis, info, xx, ss = leggi_piano(pre)
    piano = [a for a in piano if a["blocco"] == v]
    png, ident = D.immagini(vis,OUT/pre,False)
    ck = F.checkpoint(v)
    esigi(ident == info and ck == idx["pesi"][v], "sorgenti")
    lm = T.caricamento.carica_violetto("cuda")
    if v == "rif":
        model,rep,proc = None,None,T.pilota.processore_cpu()
    else:
        cfg = G.basi("S" if v=="I" else v)
        model,proc,rep = T.caricamento.costruisci(cfg,"cuda",adapter=Path(ck["percorso"]))
        model.eval()
    esigi(G.template(proc) == F.TEMPLATE, "template")
    prima = verifica_pesi(lm,model,rep,ck)
    avvio = parametri(pre,v,ck,prima,piano)
    P.write_new_json(out/"avvio.json",avvio)
    salvati = []
    if ripresa != "0":
        esigi(ripresa.isdecimal() and not (OUT/ripresa/"indice.json").exists()
              and F.H.leggi(OUT/ripresa/"avvio.json") == avvio, "origine del recupero")
        salvati = F.archivio(OUT/ripresa/"record",len(piano),parziale=True)
        esigi(all(r["job"] == ripresa for r in salvati), "job di origine")
    dest = out/"record"
    dest.mkdir()
    carico = time.monotonic()-t0
    iniziale = v=="I"
    prova = None
    if model is not None:
        casi = [next(a for a in piano if a["contesto"] == c) for c in "AB"]
        prova = M.collaudo(model,*(ingresso(proc,a,vis,png,info,xx) for a in casi),iniziale)
        prova["ordini"] = [a["ordine"] for a in casi]
        P.write_new_json(out/"tecnica.json",prova)
    archivio, visti = {}, set()
    for j,a in enumerate(piano):
        modo = a["assetto"]
        primo = (modo,a["compito"]) not in visti
        visti.add((modo,a["compito"]))
        r = dict(job=out.name, richiesta=a)
        if j < len(salvati):
            r = salvati[j]
        elif a["riuso"] is not None:
            r["riferimento"] = impronta(archivio[a["riuso"]])
        else:
            b = ingresso(proc,a,vis,png,info,xx)
            m = model if model is not None else lm
            libera, campione = M.libera(m,proc,b,modo,iniziale,a["limite"],primo)
            r.update(libera)
            target = ss[a["sonda"]]
            r["sonda"] = M.sonda(m,b,modo,iniziale,target,primo)
            if primo:
                r["confronto"] = M.confronto(m,b,modo,iniziale,campione,r["g"]["token_ids"],target)
            del campione
        certifica(r,a,xx,ss,ck,proc.tokenizer,archivio)
        F.salva(dest,j,r)
        if primo or (j+1)%25 == 0:
            print(v,j+1,len(piano),modo,a["compito"],round(time.monotonic()-t0,2),flush=True)
    dopo = verifica_pesi(lm,model,rep,ck)
    esigi(prima == dopo and F.checkpoint(v) == ck, "pesi dopo")
    rr = list(archivio.values())
    F.sigilla(out,pre=pre,blocco=v,totale=len(rr),digest=impronta(rr),carico=carico,
              dopo=dopo,tecnica=prova,secondi=time.monotonic()-t0,ripresa=ripresa,recuperati=len(salvati))


def verifica_rettangoli(records):
    visti = {}
    for r in records:
        a = r["richiesta"]
        if a["assetto"] == "000" and a["contesto"] in ("verticale","orizzontale"):
            k = a["nome"],a["compito"],a["membro"]
            z = r["sonda"]
            x = (r["g"]["prompt_ids"],r["g"]["token_ids"],r["prima"],
                 z["decisione"] if z else None,r["audit"]["embedding"])
            esigi(visti.setdefault(k,x) == x,"parità rettangoli 000")
    esigi(len(visti)==136, "rettangoli")


def rileggi(out, pre, *jobs):
    idx, piano, vis, info, xx, ss = leggi_piano(pre)
    v,k,selezione,src = D.fonti()
    esigi(v == vis and src == idx["sorgenti"] and k == F.H.leggi(OUT/pre/"chiavi.json")
          and selezione == F.H.leggi(OUT/pre/"selezione.json"), "chiavi e selezione")
    png, ident = D.immagini(vis,OUT/pre,False)
    proc = T.pilota.processore_cpu()
    pesi = F.sorgenti()
    esigi(ident == info and pesi == idx["pesi"] and
          D.congela(proc,v,k,png,ident,pesi) == (piano,xx,ss), "ricostruzione indipendente")
    archivio, fonti, nativi = {}, {}, set()
    for v,job in zip(S.BLOCCHI,jobs,strict=True):
        info = F.indice_job(job)
        attese = [a for a in piano if a["blocco"] == v]
        ck = pesi[v]
        esigi(info["blocco"] == v and info["pre"] == pre and F.H.leggi(OUT/job/"avvio.json") ==
              parametri(pre,v,ck,info["dopo"],attese), "avvio e pesi")
        if v != "rif":
            prova = info["tecnica"]
            esigi(F.H.leggi(OUT/job/"tecnica.json")==prova and prova["ripristino"], "collaudo")
            nativi.add((prova["input"],prova["maschera"],prova["nativo"]))
        rr = F.archivio(OUT/job/"record",len(attese))
        n = info["recuperati"]
        if n:
            esigi(F.archivio(OUT/info["ripresa"]/"record",n) == rr[:n], "origine prefisso")
        esigi(impronta(rr) == info["digest"] and info["totale"] == len(rr), "digest")
        visti = set()
        for j,(r,a) in enumerate(zip(rr,attese,strict=True)):
            esigi(r["job"] == (info["ripresa"] if j<n else job), "job")
            certifica(r,a,xx,ss,ck,proc.tokenizer,archivio)
            percorso = a["assetto"],a["compito"]
            if percorso not in visti:
                esigi(len(r["confronto"]) == min(8,r["g"]["passi"]) and
                      r["confronto"][0]["cache"] == r["prima"]["vocabolario"]
                      and (not r["sonda"] or "scarto_ce" in r["sonda"]), "primo caso")
                visti.add(percorso)
        fonti[v] = dict(job=job, indice=P.sha256_file(OUT/job/"indice.json"), digest=info["digest"],
                        totale=len(rr), secondi=info["secondi"], carico=info["carico"])
        print(v,fonti[v],flush=True)
    esigi(len(nativi)==1, "000 su adapter differenti")
    records = list(archivio.values())
    verifica_rettangoli(records)
    S.copertura([r["richiesta"] for r in records])
    esigi(sum("g" in r for r in records) == 6760, "fisiche")
    scrivi(out/"record.jsonl",records)
    esigi(leggi(out/"record.jsonl")==records, "archivio CPU")
    F.sigilla(out,pre=pre,fonti=fonti,nativo=list(nativi.pop()),digest=impronta(records),totale=len(records))


def rapporto(out, cpu):
    from limite_vl.sensibilita_analisi import tabelle
    indice = F.indice_job(cpu)
    pre = indice["pre"]
    _, piano, _, _, _, ss = leggi_piano(pre)
    rr = leggi(OUT/cpu/"record.jsonl")
    esigi(indice["digest"] == impronta(rr) and [r["richiesta"] for r in rr] == piano, "certificato")
    dati = tabelle(rr,F.H.leggi(OUT/pre/"chiavi.json"),ss)
    costi = []
    for v in S.BLOCCHI:
        fisiche = [r for r in rr if r["richiesta"]["blocco"] == v and "g" in r]
        sonde = [r["sonda"] for r in fisiche if r["sonda"]]
        costi.append(dict(indice["fonti"][v], blocco=v, fisiche=len(fisiche), sonde=len(sonde),
                          passi=sum(r["g"]["passi"] for r in fisiche),
                          libera_s=sum(r["g"]["tempo_s"] for r in fisiche),
                          sonda_s=sum(s["secondi"] for s in sonde),
                          picco_byte=max(r["g"]["picco_byte"] for r in fisiche)))
    dati["costi"] = costi
    for nome,rows in dati.items():
        file = out/(nome+".jsonl")
        scrivi(file,rows)
        esigi(leggi(file)==rows,nome)
        print(nome,len(rows),P.sha256_file(file))
    F.sigilla(out,pre=pre,cpu=cpu,origine=indice["digest"],completo=True,logiche=len(rr),costi=costi)


def main(op, destinazione, *args):
    out = Path(destinazione)
    esigi(out == OUT/os.environ["SLURM_JOB_ID"] and P.code_identity()["commit"] == os.environ["C3_SHA"]
          and os.environ["SEED"] == str(S.A.SEME), "job")
    print(sys.executable,sys.version,torch.__version__,torch.version.cuda,sorted(os.sched_getaffinity(0)))
    if op == "pv-premesse-gpu":
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
        print(torch.cuda.get_device_properties(0))
    out.mkdir(parents=True)
    P.write_new_json(out/"comando.json",dict(argv=sys.argv,eseguibile=sys.executable,prior=os.environ["C3_PRIOR"],
                     seme=S.A.SEME,sha=os.environ["C3_SHA"],torch=torch.__version__,cuda=torch.version.cuda,
                     determinismo=torch.are_deterministic_algorithms_enabled()))
    {"pv-premesse-pre":D.prepara, "pv-premesse-gpu":genera, "pv-premesse-cpu":rileggi,
     "pv-premesse-rapporto":rapporto}[op](out,*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
