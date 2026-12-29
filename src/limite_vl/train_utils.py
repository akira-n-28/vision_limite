"""Loss a blocchi e accumulo. supervised_chunked_ce (scheda §25) applica la testa alle sole posizioni
supervisionate; chunked_ce resta il percorso dei run storici. token_supervisionati, pesi_accumulo e dividi_microbatch
servono al passo accumulato del trainer (scripts/pilota1_addestramento.py, addestramento.esempi_per_microbatch)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_ce(model, hidden: torch.Tensor, labels: torch.Tensor, chunk: int = 2048, *, per_riga=None) -> torch.Tensor:
    """CE con soft-capping calcolata a blocchi di token; hidden = output dopo la norm finale.

    `model` è il LimiteForCausalLM (serve `_softcapped_logits`). Media sui token con label != -100.
    """
    softcap = getattr(model, "_softcapped_logits", None)
    if softcap is None:
        raise RuntimeError("manca model._softcapped_logits")
    h = hidden[:, :-1]
    y = labels[:, 1:]
    total = hidden.new_zeros((), dtype=torch.float32)
    count = (y != -100).sum()
    for s in range(0, h.shape[1], chunk):
        def piece(hh, yy):
            logits = softcap(hh).float()
            if per_riga is not None and len(per_riga)<(h.shape[1]+chunk-1)//chunk:
                with torch.no_grad():
                    per_riga.append(torch.stack([F.cross_entropy(l,y,ignore_index=-100,reduction="sum")
                                                 for l,y in zip(logits,yy,strict=True)]))
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yy.reshape(-1),
                                   ignore_index=-100, reduction="sum")
        total = total + checkpoint(piece, h[:, s:s + chunk], y[:, s:s + chunk], use_reentrant=False)
    return total / count.clamp(min=1)


def token_supervisionati(labels: torch.Tensor) -> int:
    """Posizioni che entrano nella media di chunked_ce: dopo lo shift causale, labels[:, 1:] != -100. È il denominatore
    effettivo della loss prima del clamp(min=1); le label delle righe di padding valgono -100 e non contano."""
    return int((labels[:, 1:] != -100).sum())


def pesi_accumulo(token: list[int]) -> list[float]:
    """Pesi della loss di ciascun microbatch di un passo accumulato: w_i = t_i / T, con t_i = token_supervisionati del
    microbatch e T la loro somma. Poiché chunked_ce del microbatch vale S_i / t_i (S_i = somma delle cross-entropy delle
    sue posizioni), sum_i w_i loss_i = sum_i S_i / T, cioè chunked_ce del lotto fisico con tutti gli esempi, e
    l'accumulo dei backward di w_i loss_i dà il suo gradiente. La media al 50% delle loss di due microbatch con t_1 !=
    t_2 darebbe invece un altro gradiente. T = 0: chunked_ce del lotto fisico vale 0 (denominatore clamp(min=1)) con
    gradiente nullo; qui tutti i pesi sono 0, quindi loss pesata 0 e gradiente accumulato nullo, come nel lotto fisico.
    Un microbatch con t_i = 0 e T > 0 ha peso 0 (la sua chunked_ce vale 0 e non contribuisce)."""
    if not token or any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in token):
        raise ValueError(f"token supervisionati {token!r}: attesi interi >= 0, almeno uno")
    tot = sum(token)
    return [t / tot for t in token] if tot else [0.0] * len(token)


def dividi_microbatch(lunghezze: list[int], capacita: int) -> list[list[int]]:
    """Microbatch di un lotto per l'accumulo dei gradienti. Le posizioni del lotto (0..n-1, l'ordine del piano) si
    ordinano in modo stabile per (lunghezza, posizione) e si tagliano in gruppi consecutivi di `capacita`: il primo ha
    gli esempi più corti, l'ultimo può essere più corto degli altri; dentro ciascun microbatch torna l'ordine originale.
    Con 32 esempi e capacità 16 è la divisione B32A del collaudo 32264 (scheda §26: 16 corti e 16 lunghi, ciascuno col
    proprio padding; il protocollo si legge alla revisione 7ce1d4b). Un lotto di al più `capacita` esempi resta un solo
    microbatch nell'ordine originale; ogni posizione compare una volta, nessun microbatch è vuoto."""
    if not isinstance(capacita, int) or isinstance(capacita, bool) or capacita < 1:
        raise ValueError(f"capacità del microbatch {capacita!r}: atteso un intero >= 1")
    if not lunghezze:
        raise ValueError("lotto vuoto: nessun microbatch")
    ordine = sorted(range(len(lunghezze)), key=lambda i: (lunghezze[i], i))
    return [sorted(ordine[s:s + capacita]) for s in range(0, len(ordine), capacita)]


def supervised_chunked_ce(model, hidden: torch.Tensor, labels: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Come chunked_ce, con la testa applicata alle sole posizioni supervisionate (scheda §25): dopo lo shift causale si
    selezionano gli stati di hidden[:, :-1] con labels[:, 1:] != -100 (maschera booleana, ordine riga per riga), poi
    _softcapped_logits e la cross-entropy a blocchi di `chunk` posizioni selezionate, ciascuno con checkpoint. Il decoder
    elabora sempre l'intera sequenza; soft-capping e media sui token validi sono quelli di chunked_ce. Il gradiente
    torna a hidden attraverso la selezione: zero nelle posizioni non supervisionate, come in chunked_ce, dove quelle
    righe hanno gradiente dei logit nullo. Senza label valide la loss è 0 come in chunked_ce, resta collegata al grafo
    (somma di una fetta vuota di hidden) e il backward dà gradienti nulli invece di fallire, senza moltiplicazioni su
    matrici vuote."""
    softcap = getattr(model, "_softcapped_logits", None)
    if softcap is None:
        raise RuntimeError("manca model._softcapped_logits")
    y = labels[:, 1:]
    mask = y != -100
    h = hidden[:, :-1][mask]
    t = y[mask]
    if h.shape[0] == 0:
        return hidden[:, :0].float().sum()
    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk):
        def piece(hh, yy):
            logits = softcap(hh).float()
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yy.reshape(-1), reduction="sum")
        total = total + checkpoint(piece, h[s:s + chunk], t[s:s + chunk], use_reentrant=False)
    return total / mask.sum()
