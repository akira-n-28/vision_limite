"""Congelamento CPU prima dell'inferenza. Nessuna predizione storica."""
from collections import Counter
from itertools import product
import json

import torch

import prevenzione_finale as F
from diagnosi_avvio import digest
from prevenzione_finale import B, G, I, OUT, P, T, U, esigi, impronta, leggi, scrivi
from limite_vl import sensibilita as S

BASE = I.R.BASE
METADATI = "90db05d54646fc56383e831b9e5025226d592f02bfdfcae747dc4902e9f718fe"
PESI = "b5b305925b07bdc3d7ae119e138f97b709658f5bcce2f18478f3a44707f8087f"
VISION = "be63525f0aa18ce074ee4421a3d78fb6f350aacb800d131d34952d65d19ad816"
MATRICE = "fb93f111a96e27d0dcc2106135047247a2cce51175e5501504b624913f7766b1"


def fonti(base=BASE, out=OUT):
    orig = I.R.ORIGINE["istanze.jsonl"]
    sha = U.INDICI["33485"]
    ris = json.loads(B.verificati(out/"33485/indice.json", sha))
    train = json.loads(B.verificati(out/"33486/indice.json", METADATI))
    esigi(ris["origine"]["istanze.jsonl"] == orig and train["riserve"] == sha and
          train["piano"] == 4096 and ris["job"] == "33485" and train["job"] == "33486", "indici")
    files = {"33400/istanze.jsonl": orig,
             "33485/chiavi/istanze.jsonl": ris["file"]["chiavi/istanze.jsonl"],
             "33486/geometrie.jsonl": train["file"]["geometrie.jsonl"]}
    dati = []
    for nome,digest in files.items():
        p = base/"istanze.jsonl" if nome.startswith("33400") else out/nome
        dati.append([json.loads(l) for l in B.verificati(p,digest).splitlines()])
    esigi(list(map(len,dati)) == [1184,160,4096], "metadati")
    return (*S.pannello(dati[0], dati[1]+dati[2]), dict(files, riserve=sha, geometrie=METADATI))


def immagini(vis, pre, crea):
    png, info = {}, {}
    for x in vis.values():
        for c in (*S.STANDARD,"nativo","A","B"):
            nome = S.immagine(x,c)
            dims = S.STANDARD.get(c, x["dimensioni"])
            if nome not in png:
                if c in ("A","B"):
                    raw = B.verificati(BASE/nome, x["png"]["AB".index(c)])
                else:
                    if crea:
                        esigi(I.R.sfondo(pre,dims) == nome, "sfondo")
                    raw = (pre/nome).read_bytes()
                png[nome] = raw
                info[nome] = I.immagine(nome, raw, dims)
            esigi(info[nome]["dimensioni"] == dims, "griglia")
    return png, info


def codifica(proc, r, vis, png, info):
    testo = vis[r["nome"]]["testi"][r["compito"]+r["membro"]]
    b,d = I.codifica(proc,r,testo,png,info)
    mask = b["attention_mask"]
    pos = mask.cumsum(1)-1
    esigi(pos.tolist() == [list(range(len(d["ids"])))], "posizioni")
    tensori = {k:[str(v.dtype), list(v.shape), digest(v)] for k,v in b.items()}
    return b, dict(d, testo=testo, tensori=tensori, maschera=digest(mask), posizioni=digest(pos))


def congela(proc, vis, chiavi, png, info, pesi):
    esigi(G.template(proc) == F.TEMPLATE and impronta(pesi) == PESI, "template o pesi")
    righe = S.matrice(vis)
    esigi(impronta(righe) == MATRICE, "matrice indipendente")
    ingressi, sonde, indici, visti = {}, {}, {}, {}
    for j in range(0,len(righe),2):
        coppia = righe[j:j+2]
        a = coppia[0]
        nome,q,c = a["nome"], a["compito"], a["contesto"]
        key = "/".join([nome,q,c])
        if key not in sonde:
            for r in coppia:
                x = codifica(proc,r,vis,png,info)[1]
                indici[key+r["membro"]] = ident = impronta(x)
                esigi(ingressi.setdefault(ident,x) == x, "collisione")
            xx = [ingressi[indici[key+m]] for m in "AB"]
            sonde[key] = S.contrasto(proc.tokenizer,xx,q,chiavi[nome]["valori"][q])
        for i,r in enumerate(coppia,j):
            x = indici[key+r["membro"]]
            ident = S.identita(r,ingressi[x],pesi[r["blocco"]],F.TEMPLATE,sonde[key])
            r.update(ordine=i, ingresso=x, sonda=key, identita=ident, riuso=None)
            if ident in visti:
                r["riuso"] = S.rinvio(r,visti[ident])
            else:
                visti[ident] = r
    for n in vis:
        for q in S.COMPITI:
            k = f"{n}/{q}/"
            ss = [sonde[k+c] for c in ("puro",*S.STANDARD,"nativo","A","B")]
            esigi(len({impronta(s["candidati"]) for s in ss}) == 1, "candidati")
            for m in "AB":
                xx = [ingressi[indici[k+c+m]] for c in ("nativo","A","B","verticale","orizzontale")]
                esigi(len({tuple(x["ids"]) for x in xx[:3]}) == 1 and len({x["pixel"] for x in xx[:3]}) == 3
                      and xx[3]["ids"] == xx[4]["ids"] and xx[3]["token_visivi"] == xx[4]["token_visivi"] == 320,
                      "croce o rettangoli")
    for q,c in product(S.COMPITI, ("puro",*S.STANDARD,"nativo","A","B")):
        esigi(any(sonde[f"{n}/{q}/{c}"]["allineata"] for n in vis), f"contrasto assente {q} {c}")
    esigi(len(visti) == 6760 and sum(r["limite"] for r in visti.values()) == 372736, "costo")
    return righe, ingressi, sonde


@torch.no_grad()
def prepara(out):
    vis, chiavi, selezione, sorgenti = fonti()
    png, info = immagini(vis,out,True)
    pesi = F.sorgenti()
    lm = T.caricamento.carica_violetto("cpu")
    model,proc,rep = T.caricamento.costruisci(G.basi("S"),"cpu",adapter=F.H.I)
    model.eval()
    prova = F.controlla(lm,model,rep,pesi["I"])
    esigi(prova["vision"] == VISION, "encoder")
    model.remove_hooks()
    righe, ingressi, sonde = congela(proc,vis,chiavi,png,info,pesi)
    for nome,dati in (("visibili",vis), ("chiavi",chiavi), ("ingressi",ingressi), ("sonde",sonde),
                      ("selezione",selezione), ("immagini",info)):
        P.write_new_json(out/(nome+".json"),dati)
        esigi(F.H.leggi(out/(nome+".json")) == dati, nome)
    scrivi(out/"piano.jsonl",righe)
    esigi(leggi(out/"piano.jsonl") == righe, "piano")
    print("Non allineate", Counter(s["motivo"] for s in sonde.values() if not s["allineata"]))
    F.sigilla(out, sorgenti=sorgenti, pesi=pesi, modello_cpu=prova, template=F.TEMPLATE,
              matrice=MATRICE, piano=impronta(righe), fisiche=6760, logiche=len(righe), seme=S.A.SEME)
