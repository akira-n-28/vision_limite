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
qualunque sia il numero di esempi per passo. `confronta_consumati` confronta il piano con consumati.tsv di un run e
valuta il criterio richiesto (`CRITERI`): `coppie`, ogni coppia (passo, scena) uguale, per riprodurre un run; `sequenza`,
stesse scene nello stesso ordine con confini dei lotti diversi, per un piano con un altro numero di esempi per passo.

**Registro di un run.** `verifica_registro` controlla consumati.tsv contro il piano senza scriverlo: le righe fino
all'ultimo checkpoint completato devono essere, nella stessa posizione, le coppie del piano per quei passi; le righe
successive, scritte da un tentativo interrotto dopo quel checkpoint, si scartano (il trainer le rifà).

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
    if any("passaggio" in s for s in scenes):
        if epoche != 1:
            raise ValueError("passaggi: richiesta una sola epoca")
        return Piano(seme, epoche, esempi_per_passo, esempi_per_riga,
                     tuple(_passaggi(scenes, seme, esempi_per_passo)))
    flow = dati.ordine(scenes, seme, epoche)
    return Piano(seme, epoche, esempi_per_passo, esempi_per_riga,
                 tuple(tuple(b) for b in dati.lotti(flow, esempi_per_passo)))


def _passaggi(scenes, seme, batch):
    """Formato opzionale del corpus. Nessuna informazione d'ordine nei nomi."""
    import random
    from .f1_dati import COMPITI_PREVENZIONE, PREVENZIONE
    tipi = ("mm",)*4 + COMPITI_PREVENZIONE
    if len(scenes) % (16*batch):
        raise ValueError("passaggi: gruppo incompleto")
    for p in (1, 2):
        rng = random.Random(f"passaggi/{seme}/{p}")
        gruppi = {t: [] for t in tipi}
        for s in scenes:
            if s.get("passaggio") == p:
                t = s["compito"] if s["origine"] == PREVENZIONE else "mm"
                if t not in gruppi:
                    raise ValueError("passaggi: compito")
                gruppi[t].append(s["scena"])
        n = len(scenes)//(16*batch)
        for t, ids in gruppi.items():
            if len(ids) != n * batch * tipi.count(t):
                raise ValueError(f"passaggi: quota {p}/{t}")
            ids.sort()
            rng.shuffle(ids)
        for _ in range(n):
            ordine = list(tipi)
            rng.shuffle(ordine)
            for t in ordine:
                yield tuple(gruppi[t].pop() for _ in range(batch))


def leggi_tsv(path: Path) -> list[tuple[int, str]]:
    """Coppie (passo, scena) di un file nel formato di consumati.tsv e piano.tsv, con la numerazione dei passi di un
    run: il primo passo è 0 e ogni riga successiva appartiene allo stesso passo o al successivo. I lotti possono avere
    lunghezze diverse, l'ultimo compreso. Un passo iniziale diverso da 0, un salto o un ritorno a un passo precedente
    rendono il file malformato: ValueError con la prima riga incoerente e il passo osservato."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith(INTESTAZIONE):
        raise ValueError(f"{path}: intestazione diversa da {INTESTAZIONE!r}")
    rows = []
    for n, line in enumerate(text[len(INTESTAZIONE):].splitlines(), 2):
        parts = line.split("\t")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1]:
            raise ValueError(f"{path}: riga {n} non è «passo<TAB>scena»: {line!r}")
        step = int(parts[0])
        prev = rows[-1][0] if rows else None
        if prev is None and step != 0:
            raise ValueError(f"{path}: riga {n}: primo passo {step}, atteso 0 (numerazione dei passi malformata)")
        if prev is not None and step not in (prev, prev + 1):
            what = "salto" if step > prev else "ritorno"
            raise ValueError(f"{path}: riga {n}: passo {step} dopo il passo {prev}, attesi {prev} o {prev + 1} ({what}; "
                             "numerazione dei passi malformata)")
        rows.append((step, parts[1]))
    return rows


# Criteri del confronto con i consumati di un run di riferimento (`ricetta --verifica --riferimento-consumati TSV
# --criterio C`): il criterio si sceglie in base a ciò che il confronto deve dimostrare.
CRITERI = {
    "coppie": "ogni coppia (passo, ID) uguale al riferimento: stessi ID, stesso ordine, stessi confini dei lotti",
    "sequenza": "stessi ID del riferimento nello stesso ordine, con confini dei lotti diversi",
}


def rispetta_criterio(confronto: dict, criterio: str) -> bool:
    """Il criterio di CRITERI sul risultato di confronta_consumati."""
    if criterio == "coppie":
        return confronto["coppie_uguali"] is True
    if criterio == "sequenza":
        return confronto["sequenza_uguale"] is True and confronto["coppie_uguali"] is False
    raise ValueError(f"criterio {criterio!r}, ammessi {sorted(CRITERI)}")


def confronta_consumati(piano: Piano, path: Path, criterio: str | None = None) -> dict:
    """Il piano contro consumati.tsv di un run: coppie (passo, scena) uguali una per una, sequenza delle scene uguale
    (non dipende dai passi), conteggi del riferimento e prima coppia diversa. Con `criterio` (CRITERI) anche il criterio
    richiesto, la sua definizione e se è rispettato. Il riferimento si legge con leggi_tsv: con una numerazione dei passi
    malformata non si confronta (ValueError), così passi traslati con gli stessi confini non sembrano confini diversi."""
    if criterio is not None and criterio not in CRITERI:
        raise ValueError(f"criterio {criterio!r}, ammessi {sorted(CRITERI)}")
    raw = Path(path).read_bytes()
    ref = leggi_tsv(path)
    mine = piano.coppie()
    per_step = Counter(p for p, _ in ref)
    seq = [s for _, s in ref]
    first = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), None)
    if first is None and len(mine) != len(ref):
        first = min(len(mine), len(ref))
    out = {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "esposizioni": len(ref),
           "lotti": len(per_step), "ultimo_lotto": per_step[max(per_step)] if per_step else 0,
           "sha256_sequenza": sha256_testo("\n".join(seq)), "sequenza_uguale": seq == piano.flusso(),
           "coppie_uguali": mine == ref,
           "file_uguale_al_piano_tsv": hashlib.sha256(raw).hexdigest() == piano.identita()["sha256_piano_tsv"],
           "prima_coppia_diversa": None if first is None else {
               "indice": first, "piano": list(mine[first]) if first < len(mine) else None,
               "riferimento": list(ref[first]) if first < len(ref) else None}}
    if criterio is not None:
        out.update(criterio=criterio, definizione=CRITERI[criterio], rispettato=rispetta_criterio(out, criterio))
    return out


def _riga(coppia: tuple[int, str]) -> str:
    return f"{coppia[0]}\t{coppia[1]}"


def verifica_registro(path: Path, piano: Piano, fino_a: int) -> dict:
    """consumati.tsv di un run contro il piano fino al passo `fino_a` escluso (l'ultimo checkpoint completato), senza
    scrivere. Dopo l'intestazione, le prime righe devono essere, nella stessa posizione, le coppie (passo, scena) del
    piano dei passi < fino_a: una scena giusta in un passo sbagliato è una differenza. Le righe successive sono quelle
    scritte dopo il checkpoint da un tentativo interrotto e si scartano: devono dichiarare un passo >= fino_a, e l'ultima,
    se manca l'a capo finale, può essere troncata. ValueError alla prima differenza, con la riga, la coppia attesa e
    quella trovata. {"tenute", "scartate", "troncata"}: righe del prefisso, righe complete dopo il checkpoint, riga
    finale incompleta."""
    if not isinstance(fino_a, int) or isinstance(fino_a, bool) or not 0 <= fino_a <= len(piano.lotti):
        raise ValueError(f"registro: passo {fino_a!r} fuori dal piano di {len(piano.lotti)} passi")
    expected = piano.coppie()
    n = sum(len(b) for b in piano.lotti[:fino_a])
    path = Path(path)
    if not path.is_file():
        if n:
            raise ValueError(f"{path}: assente, attese {n} coppie del piano fino al passo {fino_a}")
        return {"tenute": 0, "scartate": 0, "troncata": False}
    text = path.read_text(encoding="utf-8")
    if not text.startswith(INTESTAZIONE):
        raise ValueError(f"{path}: intestazione diversa da {INTESTAZIONE!r}")
    *complete, partial = text[len(INTESTAZIONE):].split("\n")
    if len(complete) < n:
        raise ValueError(f"{path}: {len(complete)} righe complete, attese le {n} coppie del piano fino al passo {fino_a}")
    for i in range(n):
        if complete[i] != _riga(expected[i]):
            raise ValueError(f"{path}: riga {i + 2} {complete[i]!r} diversa dalla coppia del piano {_riga(expected[i])!r} "
                             f"(prima dell'ultimo checkpoint, passo {fino_a})")
    for i in range(n, len(complete)):
        parts = complete[i].split("\t")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1] or int(parts[0]) < fino_a:
            raise ValueError(f"{path}: riga {i + 2} {complete[i]!r} dopo le coppie dei passi < {fino_a} non dichiara un "
                             f"passo successivo all'ultimo checkpoint")
    return {"tenute": n, "scartate": len(complete) - n, "troncata": partial != ""}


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
        raise ValueError(f"piano: flusso {got} diverso da quello registrato dalla preparazione, "
                         f"{ordine.get('sha256_flusso')}, con lo stesso seme e le stesse epoche")
    return {**out, "confrontabile": True, "stesso_flusso": True,
            "stessi_esempi_per_passo": ordine.get("esempi_per_passo") == piano.esempi_per_passo}
