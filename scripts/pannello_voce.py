#!/usr/bin/env python3
"""Ritrova l'immagine di una voce di pannello-v3 e la confronta con un'immagine del progetto (verifica di
un'evidenza pHash della decontaminazione, per esempio F11 del campione 32078). Solo in un job SLURM CPU.

La voce si ritrova coi lettori di scripts/panel_index.py (resolve_entries), che controllano pHash e sha256 dei pixel
registrati nell'indice: un'immagine diversa è un errore. L'uscita contiene solo immagini e identità (benchmark, file,
elemento, posizione, dimensioni, hash), mai il testo delle voci: domande e soluzioni del benchmark restano fuori.

Misure:
- le due immagini: sha256 dei byte, sha256 dei pixel normalizzati, pHash, dimensioni, distanza di Hamming;
- le altre voci dello stesso elemento del benchmark in altri file (per DynaMath le varianti dello stesso id);
- quante voci del pannello cadono entro i raggi 4, 6, 8 e 10 dall'immagine del progetto e, come termine di confronto,
  dalle altre immagini indicate con --confronto (per esempio le altre formule del campione).

    srun $RUN_PYTHON -u -B scripts/pannello_voce.py --pannello DIR --voce BENCHMARK/ELEMENTO --immagine PNG \
        --uscita DIR [--confronto PNG ...]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RAGGI = (4, 6, 8, 10)
CAMPI_VOCE = ("benchmark", "file", "item", "id", "pos", "phash", "pixel_sha256", "size")


def identita(data: bytes, convenzione: str) -> dict:
    from PIL import Image

    from limite_vl.decontam import hash_image_bytes

    ph, pix, size = hash_image_bytes(data, convenzione)
    with Image.open(io.BytesIO(data)) as im:
        formato, modo = im.format, im.mode
    return {"sha256_byte": hashlib.sha256(data).hexdigest(), "byte": len(data), "formato": formato, "modo": modo,
            "dimensioni": size, "phash": None if ph is None else f"{ph:016x}", "pixel_sha256": pix}


def vicini(ph: int, hashes: list[tuple[int, int]]) -> dict:
    from limite_vl.decontam import hamming

    d = [hamming(ph, h) for _, h in hashes]
    return {"minima": min(d), **{f"entro_{r}": sum(x <= r for x in d) for r in RAGGI}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pannello", type=Path, required=True, help="cartella di pannello-v3 (index.json)")
    ap.add_argument("--voce", required=True, help="benchmark/elemento, come nelle evidenze della decontaminazione")
    ap.add_argument("--immagine", type=Path, required=True, help="immagine del progetto da confrontare")
    ap.add_argument("--confronto", type=Path, nargs="*", default=[], help="altre immagini del progetto (termine di confronto)")
    ap.add_argument("--uscita", type=Path, required=True, help="cartella nuova")
    args = ap.parse_args()

    from limite_vl.decontam import read_index
    import panel_index as PI
    from limite_vl.decontam import hamming, index_convention
    from limite_vl.provenance import code_identity

    args.uscita.mkdir(parents=True, exist_ok=False)
    index, index_sha = read_index(args.pannello)
    convenzione = index_convention(index)
    items = index["items"]
    benchmark, elemento = args.voce.split("/", 1)
    scelte = [it for it in items if it["benchmark"] == benchmark and it["item"] == elemento and it.get("pos") is not None]
    if len(scelte) != 1:
        raise SystemExit(f"{args.voce}: {len(scelte)} voci con immagine nell'indice, attesa una")
    voce = scelte[0]
    dati, errori = PI.resolve_entries([voce], convenzione)
    if errori or dati[0] is None:
        raise SystemExit(f"{args.voce}: immagine non ritrovata: {errori}")
    nostra = args.immagine.read_bytes()
    id_voce, id_nostra = identita(dati[0], convenzione), identita(nostra, convenzione)
    if (id_voce["phash"], id_voce["pixel_sha256"]) != (voce["phash"], voce["pixel_sha256"]):
        raise SystemExit("identità della voce diversa da quella dell'indice")
    estensione = {"PNG": "png", "JPEG": "jpg"}.get(id_voce["formato"], "bin")
    (args.uscita / f"voce.{estensione}").write_bytes(dati[0])

    ph_nostra = int(id_nostra["phash"], 16)
    hashes = [(i, int(it["phash"], 16)) for i, it in enumerate(items) if it.get("phash")]
    # altre voci dello stesso elemento in altri file: per DynaMath stesso id in altri campioni (varianti)
    ident = (voce.get("hints") or {}).get("id")
    stesso = [it for it in items if it["benchmark"] == benchmark and it.get("pos") is not None and ident is not None
              and (it.get("hints") or {}).get("id") == ident]
    confronto = {}
    for p in args.confronto:
        if p.resolve() == args.immagine.resolve():
            continue
        h = identita(p.read_bytes(), convenzione)["phash"]
        confronto[p.name] = vicini(int(h, 16), hashes)
    entro4 = [{k: items[i].get(k) for k in ("benchmark", "item", "pos")} | {"distanza": hamming(ph_nostra, h)}
              for i, h in hashes if hamming(ph_nostra, h) <= 4]
    conti_confronto = Counter()
    for v in confronto.values():
        for r in RAGGI:
            conti_confronto[f"immagini_con_voci_entro_{r}"] += v[f"entro_{r}"] > 0
    out = {
        "schema": "pannello-voce/1",
        "codice": code_identity(),
        "pannello": {"cartella": str(args.pannello), "index_sha256": index_sha, "convenzione": convenzione,
                     "voci": len(items), "voci_con_phash": len(hashes)},
        "voce": {k: voce.get(k) for k in CAMPI_VOCE} | {"verificata": True, "file_salvato": f"voce.{estensione}",
                                                        **{f"immagine_{k}": v for k, v in id_voce.items()}},
        "immagine": {"percorso": str(args.immagine), **id_nostra},
        "distanza_phash": hamming(ph_nostra, int(id_voce["phash"], 16)),
        "pixel_identici": id_nostra["pixel_sha256"] == id_voce["pixel_sha256"],
        "stesse_dimensioni": id_nostra["dimensioni"] == id_voce["dimensioni"],
        "vicini_dell_immagine": vicini(ph_nostra, hashes),
        "voci_entro_4": entro4,
        "stesso_elemento_altri_file": sorted(
            ({"file": it["file"], "item": it["item"], "size": it.get("size"),
              "distanza": hamming(ph_nostra, int(it["phash"], 16))} for it in stesso if it.get("phash")),
            key=lambda x: x["file"]),
        "confronto": {"immagini": len(confronto), **dict(conti_confronto), "per_immagine": confronto},
    }
    (args.uscita / "confronto.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("distanza_phash", "pixel_identici", "stesse_dimensioni",
                                          "vicini_dell_immagine")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
