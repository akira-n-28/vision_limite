#!/usr/bin/env python3
"""Test di scripts/pilota1_insiemi.py.

Senza disegno: priorità dei motivi di esclusione e controllo di separazione, che deve vedere ripetizioni, intersezioni fra
insiemi e con le esclusioni. Col disegno (matplotlib) una corsa completa in piccolo, una coppia per insieme e per
compito, con corpus, dev di candidato e insieme da escludere finti. Si controllano:
- prefissi distinti per insieme ed esito conforme, con separazione vuota;
- pacchetti di valutazione con ID opachi, senza risposte, chiave fuori dalla cartella e controllo neutro;
- tar riproducibili.
Una seconda corsa cambia solo la cartella ed esclude la prima con --escludi coppie.jsonl: nessuna istanza in comune.
La parte col disegno va in un job o sul portatile, mai sul frontend."""
from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_insiemi as job  # noqa: E402
from limite_vl import pilota1, synth  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def test_exclusion_reason():
    excluded = {"insieme sviluppo-1": {"s"}, "dev di candidato-3": {"d"}, "corpus v4": {"d", "c"}}
    used = {"u": "riservato/coords/x/a"}
    cases = [(("x", "x"), "stessa istanza in a e b"), (("s", "z"), "istanza in insieme sviluppo-1"),
             (("z", "d"), "istanza in dev di candidato-3"), (("c", "z"), "istanza in corpus v4"),
             (("z", "u"), "istanza già usata (riservato)"), (("z", "w"), "")]
    got = [(args, job.exclusion_reason(*args, excluded, used)) for args, _ in cases]
    check("motivi di esclusione nell'ordine: a = b, insiemi noti, dev di candidato, corpus, già usate",
          [g for _, g in got] == [want for _, want in cases], got)


def fake_record(split: str, pair: str, keys: tuple[str, str]) -> dict:
    variants = []
    for name, key in zip("ab", keys):
        spec = synth.make_spec(key, "coord")
        variants.append({"variante": name, "spec": spec, "istanza_sha256": pilota1.instance_digest(spec)})
    return {"coppia": pair, "insieme": split, "varianti": variants}


def test_separation_report():
    clean = [fake_record("riservato", "r0", ("k1", "k2")), fake_record("addestramento", "t0", ("k3", "k4"))]
    rep = job.separation_report(clean, {"corpus v4": {pilota1.instance_digest(synth.make_spec("k9", "coord"))}})
    check("separazione: insiemi disgiunti e nessuna esclusione toccata", rep["vuote"] and rep["ripetute"] == 0, rep)
    dirty = clean + [fake_record("sviluppo", "s0", ("k1", "k5"))]  # k1 anche nel riservato
    rep = job.separation_report(dirty, {"corpus v4": {pilota1.instance_digest(synth.make_spec("k4", "coord"))}})
    check("separazione: vede la ripetizione fra insiemi e l'istanza esclusa", not rep["vuote"] and rep["ripetute"] == 1
          and rep["fra_insiemi"]["riservato ∩ sviluppo"] == 1 and rep["con_esclusioni"]["addestramento ∩ corpus v4"] == 1,
          rep)


def fake_inputs(root: Path) -> tuple[Path, Path, Path]:
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "manifest.json").write_text(json.dumps({"generator_version": 4, "args": {"train": 40, "test": 4, "pairs": 4}}))
    dev = root / "dev.txt"
    dev.write_text("\n".join(f"synth-{i:07d}" for i in range(0, 40, 3)) + "\n")
    known = root / "noto" / "manifest.json"
    known.parent.mkdir()
    specs = [synth.make_spec("prova-escludi-0", "coord"), synth.make_spec("prova-escludi-1", "function")]
    known.write_text(json.dumps({"coppie": [{"varianti": [{"spec": s} for s in specs]}],
                                 "separazione": {"istanze_sha256": [pilota1.instance_digest(s) for s in specs]}}))
    return corpus, dev, known


def run(out: Path, key: Path, corpus: Path, dev: Path, escludi: list[Path]) -> int:
    argv = ["--out", str(out), "--chiave", str(key), "--coppie-addestramento", "1", "--coppie-sviluppo", "1",
            "--coppie-riservato", "1", "--corpus", str(corpus), "--dev-candidato", str(dev), "--campione-shard", "0",
            "--senza-slurm"]
    for e in escludi:
        argv += ["--escludi", str(e)]
    return job.main(argv)


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        corpus, dev, known = fake_inputs(tmp)
        code = run(tmp / "uno", tmp / "uno-chiave", corpus, dev, [known])
        man = json.loads((tmp / "uno" / "manifest.json").read_text())
        pairs = [json.loads(x) for x in (tmp / "uno" / "coppie.jsonl").read_text().splitlines()]
        check("corsa piccola: esito conforme, una coppia per insieme e compito", code == 0 and man["esito"] == "conforme"
              and len(pairs) == 9, man["problemi"])
        check("corsa piccola: prefissi distinti per insieme",
              all(p["chiave"].startswith(f"pilota1-{job.TAG[p['insieme']]}-{p['compito']}-") for p in pairs))
        check("corsa piccola: separazione finale vuota", man["separazione"]["controllo_finale"]["vuote"],
              man["separazione"]["controllo_finale"])
        for split in job.EVAL_SPLITS:
            root = tmp / "uno" / "valutazione" / split
            visible = [json.loads(x) for x in (root / "ingressi.jsonl").read_text().splitlines()]
            neutral = [json.loads(x) for x in (root / "ingressi_neutri.jsonl").read_text().splitlines()]
            with tarfile.open(root / "neutre.tar") as tar:
                names = set(tar.getnames())
            check(f"valutazione {split}: 6 ingressi con soli id, immagine e domanda, neutri allineati",
                  len(visible) == 6 and all(set(v) == {"id", "immagine", "domanda"} for v in visible)
                  and [(v["id"], v["domanda"]) for v in neutral] == [(v["id"], v["domanda"]) for v in visible]
                  and all(v["immagine"] in names for v in neutral))
            check(f"valutazione {split}: chiave fuori dalla cartella degli ingressi",
                  (tmp / "uno-chiave" / split / "chiave.jsonl").is_file() and not (root / "chiave.jsonl").exists())
        dev_pairs = [p for p in pairs if p["insieme"] == "sviluppo"]
        with tarfile.open(tmp / "uno/png/sviluppo.tar") as tar:
            pngs = {v["scena"]: tar.extractfile(v["png"]["membro"]).read() for p in dev_pairs for v in p["varianti"]}

        def problems():
            return job.check_package("sviluppo", tmp / "uno", tmp / "uno-chiave", dev_pairs, pngs)

        root = tmp / "uno/valutazione/sviluppo"
        path = root / "ingressi_neutri.jsonl"
        lines = path.read_text().splitlines(keepends=True)
        for cause, bad in (("riga mancante", lines[:-1]), ("ordine invertito", lines[::-1]),
                           ("domanda diversa", [json.dumps(dict(json.loads(lines[0]), domanda="?")) + "\n", *lines[1:]])):
            path.write_text("".join(bad))
            check(f"T2: rifiuto per {cause}", any("ingressi neutri" in error for error in problems()))
        path.write_text("".join(lines))
        with tarfile.open(root / "neutre.tar") as tar:
            images = {m.name: tar.extractfile(m).read() for m in tar}
        v = dev_pairs[0]["varianti"][0]
        w, h = v["png"]["dimensioni"]
        for cause, bad_png in (("dimensioni errate", job.png_white(w + 1, h)), ("immagine vera", pngs[v["scena"]])):
            images[f"neutre/{w}x{h}.png"] = bad_png
            with tarfile.open(root / "neutre.tar", "w") as tar:
                for name, data in images.items():
                    job.provenance.add_member(tar, name, data, mtime=job.TAR_MTIME)
            check(f"T2: rifiuto per {cause}", any("non bianca" in error for error in problems()))

        with tarfile.open(tmp / "uno" / "png" / "riservato.tar") as tar:
            members = tar.getmembers()
        check("tar riproducibili: data fissa, proprietario e permessi uniformi",
              all(m.mtime == job.TAR_MTIME and m.uid == 0 and m.mode == 0o644 for m in members) and len(members) == 6)
        code2 = run(tmp / "due", tmp / "due-chiave", corpus, dev, [known, tmp / "uno" / "coppie.jsonl"])
        pairs2 = [json.loads(x) for x in (tmp / "due" / "coppie.jsonl").read_text().splitlines()]
        d1 = {v["istanza_sha256"] for p in pairs for v in p["varianti"]}
        d2 = {v["istanza_sha256"] for p in pairs2 for v in p["varianti"]}
        check("seconda corsa con la sola cartella cambiata e --escludi della prima: nessuna istanza in comune",
              code2 == 0 and len(d2) == 18 and not d1 & d2, f"in comune {len(d1 & d2)}")


if __name__ == "__main__":
    test_exclusion_reason()
    test_separation_report()
    if "--senza-disegno" not in sys.argv:
        test_end_to_end()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
