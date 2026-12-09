"""Piano di consumo di un run: quali scene il trainer consuma, in quale ordine e in quali passi
(scripts/pilota1_addestramento.py, `addestra`). È separato dall'identità del corpus, cioè dal manifest della preparazione
e dagli sha256 dei suoi file (limite_vl.f1_dati.verifica_file): lo stesso corpus può alimentare piani diversi.

**Costruzione.** `costruisci` usa pilota1_dati.ordine (una permutazione delle scene per epoca, col seme) e
pilota1_dati.lotti (passi consecutivi di `esempi_per_passo` scene; l'ultimo può essere più corto), gli stessi del trainer
storico. Il piano è immutabile: il trainer consuma i lotti del piano che riceve, senza ricalcolarli.

**Identità** (`Piano.identita`):
- `sha256_flusso`: sha256 delle scene nell'ordine, una per riga. È il valore `sha256_flusso` del manifest della
  preparazione e `sha256_sequenza` dei consumati del trainer; non dipende dagli esempi per passo;
- `sha256_piano_tsv`: sha256 di piano.tsv, cioè `passo<TAB>scena` e una riga per esposizione, nel formato di
  consumati.tsv. Un run completo che consuma il piano scrive un consumati.tsv identico byte per byte a piano.tsv.

**Confronti.** `confronta_preparazione` lega il piano al flusso registrato dalla preparazione del corpus (campo `ordine`
del manifest) solo quando seme ed epoche coincidono: allora le scene e il loro ordine devono essere gli stessi,
qualunque sia il numero di esempi per passo. `confronta_consumati` confronta il piano con consumati.tsv di un run, coppia
(passo, scena) per coppia.

Solo libreria standard."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import pilota1_dati as dati

INTESTAZIONE = "passo\tscena\n"  # come consumati.tsv del trainer
# Esempi impacchettati in una riga del lotto: per ora uno solo, come nel trainer storico (collate, un esempio per riga).
ESEMPI_PER_RIGA = (1,)


def sha256_testo(testo: str) -> str:
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Piano:
    """Piano di consumo: parametri e lotti (tuple di tuple di scene, nell'ordine dei passi)."""

    seme: int
    epoche: int
    esempi_per_passo: int
    esempi_per_riga: int
    lotti: tuple

    def flusso(self) -> list[str]:
        return [s for b in self.lotti for s in b]

    def coppie(self) -> list[tuple[int, str]]:
        return [(i, s) for i, b in enumerate(self.lotti) for s in b]

    def tsv(self) -> str:
        return INTESTAZIONE + "".join(f"{i}\t{s}\n" for i, s in self.coppie())

    def identita(self) -> dict:
        flow = self.flusso()
        return {"seme": self.seme, "epoche": self.epoche, "esempi_per_passo": self.esempi_per_passo,
                "esempi_per_riga": self.esempi_per_riga, "passi": len(self.lotti), "esposizioni": len(flow),
                "scene_distinte": len(set(flow)), "ultimo_lotto": len(self.lotti[-1]),
                "sha256_flusso": sha256_testo("\n".join(flow)), "sha256_piano_tsv": sha256_testo(self.tsv())}


def _intero(nome: str, valore, minimo: int) -> None:
    if not isinstance(valore, int) or isinstance(valore, bool) or valore < minimo:
        raise ValueError(f"piano: {nome}={valore!r}, atteso un intero >= {minimo}")


def costruisci(scenes: list[dict], seme: int, epoche: int, esempi_per_passo: int, esempi_per_riga: int = 1) -> Piano:
    """Piano delle scene date (già filtrate all'addestramento) con pilota1_dati.ordine e pilota1_dati.lotti."""
    _intero("seme", seme, 0)
    _intero("epoche", epoche, 1)
    _intero("esempi_per_passo", esempi_per_passo, 1)
    if esempi_per_riga not in ESEMPI_PER_RIGA:
        raise ValueError(f"piano: esempi_per_riga={esempi_per_riga!r}, ammessi {ESEMPI_PER_RIGA}")
    names = [s["scena"] for s in scenes]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"piano: {len(names)} scene, {len(set(names))} distinte: servono scene distinte e non nessuna")
    flow = dati.ordine(scenes, seme, epoche)
    return Piano(seme, epoche, esempi_per_passo, esempi_per_riga,
                 tuple(tuple(b) for b in dati.lotti(flow, esempi_per_passo)))


def leggi_tsv(path: Path) -> list[tuple[int, str]]:
    """Coppie (passo, scena) di un file nel formato di consumati.tsv e piano.tsv."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith(INTESTAZIONE):
        raise ValueError(f"{path}: intestazione diversa da {INTESTAZIONE!r}")
    rows = []
    for n, line in enumerate(text[len(INTESTAZIONE):].splitlines(), 2):
        parts = line.split("\t")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1]:
            raise ValueError(f"{path}: riga {n} non è «passo<TAB>scena»: {line!r}")
        rows.append((int(parts[0]), parts[1]))
    return rows


def confronta_consumati(piano: Piano, path: Path) -> dict:
    """Il piano contro consumati.tsv di un run: coppie (passo, scena) uguali una per una, sequenza delle scene uguale
    (non dipende dai passi), conteggi del riferimento e prima coppia diversa."""
    raw = Path(path).read_bytes()
    ref = leggi_tsv(path)
    mine = piano.coppie()
    per_step = Counter(p for p, _ in ref)
    seq = [s for _, s in ref]
    first = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), None)
    if first is None and len(mine) != len(ref):
        first = min(len(mine), len(ref))
    return {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "esposizioni": len(ref),
            "lotti": len(per_step), "ultimo_lotto": per_step[max(per_step)] if per_step else 0,
            "sha256_sequenza": sha256_testo("\n".join(seq)), "sequenza_uguale": seq == piano.flusso(),
            "coppie_uguali": mine == ref,
            "file_uguale_al_piano_tsv": hashlib.sha256(raw).hexdigest() == piano.identita()["sha256_piano_tsv"],
            "prima_coppia_diversa": None if first is None else {
                "indice": first, "piano": list(mine[first]) if first < len(mine) else None,
                "riferimento": list(ref[first]) if first < len(ref) else None}}


def confronta_preparazione(ordine: dict | None, piano: Piano) -> dict:
    """Il piano contro il flusso registrato dalla preparazione del corpus (campo `ordine` del manifest). Con lo stesso
    seme e le stesse epoche le scene e il loro ordine devono essere quelli registrati (ValueError altrimenti); gli esempi
    per passo possono essere diversi. Con un altro seme o altre epoche il confronto non si applica."""
    ordine = ordine or {}
    out = {"seme_preparazione": ordine.get("seme"), "epoche_preparazione": ordine.get("epoche"),
           "esempi_per_passo_preparazione": ordine.get("esempi_per_passo")}
    if ordine.get("seme") != piano.seme or ordine.get("epoche") != piano.epoche:
        return {**out, "confrontabile": False}
    got = piano.identita()["sha256_flusso"]
    if ordine.get("sha256_flusso") != got:
        raise ValueError(f"piano: flusso {got[:16]} diverso da quello registrato dalla preparazione "
                         f"({str(ordine.get('sha256_flusso'))[:16]}) con lo stesso seme e le stesse epoche")
    return {**out, "confrontabile": True, "stesso_flusso": True,
            "stessi_esempi_per_passo": ordine.get("esempi_per_passo") == piano.esempi_per_passo}
