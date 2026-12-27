"""Derivazione unica dal VT autenticato. Nessuna apertura di chiavi di valutazione."""
import os
import shutil

from prevenzione_piano import comune, scena, tipo, F, G, P, leggi, scrivi, esigi, TAR
from prevenzione_riserve import leggi_json
from limite_vl import esplicita as E

INDICI = {
    33485: "b728e9258f043838a11bccc61478f76bba3daeac0397cb60277d50ed6339a3e6",
    33486: "90db05d54646fc56383e831b9e5025226d592f02bfdfcae747dc4902e9f718fe",
    33487: "197cdc6edfa10dcf591a7ee3d7b0a1721e11b07f0b685a26396110c1ce74b8c2",
    33488: "a066384e96cfa8052963dee23949a049284281660bbc229c039e844501c3bf6f",
    33489: "2f53a19275c5299d381fd5bd6065ac7eeaabeb3be163ba0d8cb5af4c3ea7f2a5",
}
VT = "05f2e4fa67faf5754db74ec912a6485f115d6b339a968c7bc45ac9041644c42b"
PIANO = "31978a52c8f4ba35bcca23244022195f8a3ee4c02f9fbdacf1834181166bdfaa"


def verifica(root, job, *nomi):
    d = root/str(job)
    esigi(P.sha256_file(d/"indice.json")==INDICI[job], "indice "+str(job))
    idx = leggi_json(d/"indice.json")
    for nome in nomi:
        esigi(P.sha256_file(d/nome)==idx["file"][nome],nome)
    return idx


def riferimenti(root):
    verifica(root,33486,"geometrie.jsonl","calendario.jsonl","mm.jsonl")
    verifica(root,33487,"metadati.jsonl","VT/manifest.json")
    base = root/"33486"
    rows = list(comune(base,4096))
    meta = leggi(root/"33487/metadati.jsonl")
    for r,m in zip(rows,meta,strict=True):
        esigi(m==dict(scena=r["scena"],png=r["sha256"],passaggio=r["passaggio"],
                      compito=tipo(r),**r["meta"]), "metadati")
    esigi(len(rows)==len({r["scena"] for r in rows})==65536 and
          len({r["sha256"] for r in rows})==36199, "popolazione")
    return rows, {r["geometria"]:G.da_specifica(r["specifica"]) for r in leggi(base/"geometrie.jsonl")}


def deriva(rows, spec, vt):
    nuovi, problemi = [], set()
    for r,old in zip(rows,vt,strict=True):
        esigi(old==scena(r,"VT"), "VT")
        if tipo(r) in ("figura","premesse"):
            i = spec[r["meta"]["geometria"]]
            nuovi.append(dict(old,risposta=E.estendi(i,old["risposta"])))
            if tipo(r)=="premesse":
                j = len(nuovi)
                E.verifica_coppia(i,r["meta"]["operazione"],vt[j-2:j],nuovi[-2:],r["sha256"])
                problemi.add(r["meta"]["problema"])
        else:
            nuovi.append(old)
    esigi(len(problemi)==8192 and sum(x!=y for x,y in zip(vt,nuovi))==16384
          and len(nuovi)==65536, "delta")
    return nuovi


def materializza(root, out):
    src = root/"33487/VT"
    idx = verifica(root,33487,"VT/selezione.jsonl","VT/"+TAR)
    rows,spec = riferimenti(root)
    manifest,_ = F.leggi_manifest(src,VT)
    vt,_ = F.scene_selezione(src/"selezione.jsonl")
    nuovi = deriva(rows,spec,vt)
    dest = out/"Esplicita"
    (dest/"png").mkdir(parents=True)
    file = dest/"selezione.jsonl"
    scrivi(file,nuovi)
    letti,conti = F.scene_selezione(file)
    esigi(letti==nuovi,"rilettura Esplicita")
    # Una copia indipendente evita alias scrivibili coi quattro TAR storici.
    with (src/TAR).open("rb") as a, (dest/TAR).open("xb") as b:
        shutil.copyfileobj(a,b,1024**2)
    sha = P.sha256_file(dest/TAR)
    esigi(sha==idx["file"]["VT/"+TAR], "copia TAR")
    P.write_new_json(dest/"manifest.json",dict(manifest,job_id=os.environ["SLURM_JOB_ID"],
        variante="Esplicita",origine=str(src),manifest_origine=VT,conteggi=conti,
        licenza="Sintetici del progetto. Condizioni di VT, SCHEDA_PILOTA_1 §§6,16. Nessun font distribuito.",
        file=[dict(file=TAR,sha256=sha),dict(file=file.name,sha256=P.sha256_file(file))]))
    F.verifica_ordine(dest,letti,manifest["ordine"])
    return rows
