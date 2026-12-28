"""Risposte autocontenute, una pubblicazione durevole per identità fisica."""
import json
import os
import time

from batteria_rinvii import firma, esigi


def sincronizza(d):
    fd = os.open(d,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def pubblica(p,x):
    """Il link atomico non sostituisce mai un file. Un .part non è un certificato."""
    esigi(p.resolve()==p and not os.path.lexists(p), "pubblicazione duplicata")
    tmp = p.with_suffix(p.suffix+".part")
    with tmp.open("x") as f:
        json.dump(x,f,ensure_ascii=False,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,p)
    sincronizza(p.parent)
    tmp.unlink()
    sincronizza(p.parent)


def registra(d,h,record):
    esigi(record["fisica"]==h and record["job"]==d.parent.name, "registrazione")
    pubblica(d/(h+".json"),dict(dati=record,sha256=firma(record)))


def rileggi(dirs,piano):
    result = {}
    for d in dirs:
        esigi(d.resolve()==d, "alias")
        for p in sorted(d.glob("*.json")):
            esigi(p.resolve()==p and p.stem in piano and p.stem not in result, "estranea o duplicata")
            x = json.loads(p.read_bytes())
            r = x["dati"]
            esigi(x["sha256"] == firma(r) and r["fisica"]==p.stem and r["job"]==d.parent.name,
                  "risposta corrotta")
            result[p.stem] = r
    return result


def mancanti(piano,prior,verifica):
    records = rileggi(prior,piano)
    for h,r in records.items():
        verifica(h,r,piano[h])
    done = [h for h in piano if h in records]
    esigi(done == list(piano)[:len(records)], "lacuna nella sequenza")
    return [h for h in piano if h not in records]


def prenota(out,h,fine):
    # La prenotazione misura anche una chiamata interrotta. Da sola non autorizza il riuso.
    if fine-time.time() < 300:
        raise TimeoutError("margine di chiusura, batteria incompleta")
    with (out/"tentativi.jsonl").open("a") as f:
        f.write(json.dumps(dict(fisica=h,job=out.name,inizio=time.time()))+"\n")
        f.flush()
        os.fsync(f.fileno())
