"""Recupero sotto esclusiva dei soli registri tecnici, mai di uno stato orfano."""
from hashlib import sha256
import json
import os
from uuid import uuid4

from . import piano, ricetta, stato_tecnico as ST
from .recupero_c3 import esigi


def pubblica(f, raw):
    tmp = f.with_name("."+f.name+"."+uuid4().hex)
    with tmp.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,f)
    ricetta._fsync_cartella(f.parent)


def identita(run, fase, start, origine):
    return dict(file=ST.metadati(run),fase=fase,inizio=start,origine=origine)


def inizia(run, job, fase, start, origine, limite):
    uid = uuid4().hex
    record = dict(identita(run,fase,start,origine),job=job,id=uid,limite=limite)
    pubblica(run/"tentativo.json",json.dumps(record).encode())
    return uid


def verifica(run, pn, fase, start, origine, x, limite, bivio=4):
    """Nessuna scrittura. x è il manifesto verificato della cella, assente prima del primo salvataggio."""
    esigi(not os.path.lexists(run/"parita-negativa.json"),"parità negativa")
    for n in ricetta.FILE_DESTINAZIONE:
        ST.controlla(run/n)
    primo = bivio if fase=="R2" else 0
    esigi(primo<=start<=limite<=len(pn.lotti),"cursore")
    if x is None:
        esigi(start==primo and ST.ultimo(run) is None and not os.path.lexists(run/"riferimento.json"),
              "origine senza puntatore ambigua")
    else:
        esigi(ST.ultimo(run)==(ST.destinazione(run,start),origine) and x["file"]==ST.metadati(run)
              and x["fase"]==fase and x["passo"]==start, "puntatore o manifesto")
    cons,passi = run/"consumati.tsv",run/"passi.jsonl"
    dati = {}
    for f in (cons,passi):
        if os.path.lexists(f):
            ST.controlla(f)
            dati[f] = f.read_bytes()
        else:
            esigi(x is None,"registro mancante")
            dati[f] = b""
    atteso = ST.prefisso(pn,fase,start,bivio).encode()
    # Solo prima del primo checkpoint si può inizializzare un registro vuoto.
    if x is not None or dati[cons]:
        if not primo:
            piano.verifica_registro(cons,pn,start)
        esigi(dati[cons].startswith(atteso) and ST.prefisso(pn,fase,limite,bivio).encode().startswith(dati[cons]),
              "prefisso o suffisso consumati")
    complete = dati[passi].split(b"\n")
    parziale = complete.pop()
    esigi(start-primo<=len(complete)<=limite-primo,"prefisso passi")
    confermati = b"".join(z+b"\n" for z in complete[:start-primo])
    if x:
        esigi(sha256(confermati).hexdigest()==x["extra"]["passi"] and
              sha256(atteso).hexdigest()==x["prefisso"],"impronta prefissi")
    for step,z in enumerate(complete,primo):
        rec = json.loads(z)
        esigi(rec["passo"]==step and rec["ids"]==list(pn.lotti[step]),"piano passi")
    prefissi = {cons:atteso,passi:confermati}
    cartella = run/"checkpoint"
    orfani = []
    if os.path.lexists(cartella):
        esigi(cartella.is_dir() and cartella.resolve()==cartella,"directory checkpoint")
        for p in cartella.iterdir():
            esigi(p.resolve()==p and not p.is_symlink(),"alias checkpoint")
            if p.name=="ULTIMO":
                continue
            if p.name in (".ULTIMO.tmp", "."+ST.destinazione(run,limite).name+".tmp"):
                orfani.append(p)
            else:
                esigi(p.name.startswith("passo-") and p.is_dir(),"checkpoint ignoto")
                passo = int(p.name[6:])
                esigi(p==ST.destinazione(run,passo),"nome checkpoint")
                if passo>start:
                    esigi(passo==limite,"orfano senza origine")
                    orfani.append(p)
    modifiche = [f for f in dati if dati[f] and dati[f]!=prefissi[f]]
    tentativo = None
    if modifiche or orfani:
        esigi(start<limite, "residui al limite già raggiunto")
        ST.controlla(run/"tentativo.json")
        tentativo = json.loads((run/"tentativo.json").read_bytes())
        esigi(tentativo.get("job") and tentativo["limite"]==limite and
              all(tentativo[k]==v for k,v in identita(run,fase,start,origine).items()),"tentativo ambiguo")
        for z in complete[start-primo:]:
            esigi(json.loads(z)["tentativo"]==tentativo["id"],"passo di altro tentativo")
        if parziale:
            prossimo = primo+len(complete)
            inizio = json.dumps(dict(passo=prossimo,tentativo=tentativo["id"]))[:-1].encode()
            esigi(prossimo<limite and (inizio.startswith(parziale) or parziale.startswith(inizio)),"riga troncata")
    return dati,prefissi,orfani,tentativo


def allinea(run, verifica):
    dati,prefissi,orfani,tentativo = verifica
    if tentativo:
        archive = run/("interruzione-"+uuid4().hex)
        archive.mkdir()
        digests = {}
        for f,raw in dati.items():
            dest = archive/f.name
            pubblica(dest,raw)
            esigi(dest.read_bytes()==raw,"copia registro")
            digests[f.name] = sha256(raw).hexdigest()
        nota = dict(tentativo=tentativo,sha256=digests,orfani=[p.name for p in orfani],
                    byte_confermati={f.name:len(v) for f,v in prefissi.items()})
        pubblica(archive/"provenienza.json",json.dumps(nota).encode())
        ricetta._fsync_cartella(run)
        for p in orfani:
            os.rename(p,archive/p.name)
            ricetta._fsync_cartella(archive)
            ricetta._fsync_cartella(p.parent)
    for f,raw in prefissi.items():
        if dati[f]!=raw or not f.exists():
            pubblica(f,raw)
    return archive.name if tentativo else None
