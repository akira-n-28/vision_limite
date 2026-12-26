"""Interventi reversibili solo nel prefill visivo, con controllo all'inserimento."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import partial

import torch

import diagnosi_avvio as A
import diagnosi_piano as D
import diagnosi_rami as B
from diagnosi_piano import V, esigi
from limite_vl.processing import IMAGE_PAD_ID as PAD, VISION_START_ID as START, VISION_END_ID as END


def percorso(cella):
    if cella in D.CELLE:
        return cella[0] == "1", (cella[1] == "1",)*2, cella[2] == "1"
    esigi(cella in B.ASSETTI, "assetto")
    return (cella not in (B.RAMI, B.NULLO),
            (cella in (B.COMPLETO, B.RAMI, B.P8), cella in (B.COMPLETO, B.RAMI, B.P16)), True)


def verifica_valori(mod, ids, out, politica):
    """Lookup senza hook. Anche delimitatori e testo devono coincidere bit per bit."""
    pad = ids == PAD
    atteso = mod.forward(ids)
    if politica == "zero":
        atteso[pad] = 0
    esigi(politica in ("zero", "token") and out.dtype == atteso.dtype and
          torch.isfinite(out).all() and torch.equal(out, atteso), "valori effettivi")
    return dict(politica=politica, dtype=str(out.dtype), posizioni=pad.nonzero()[:, 1].tolist(),
                sostituzioni=int(pad.sum()) if politica == "token" else 0,
                esterni=A.digest(out[~pad]), effettivi=A.digest(out), ids_valori=A.digest(ids))


@contextmanager
def intervento(model, cella, *, passate=1, iniziale=False, valori_patch=None):
    """Una cella per chiamata. Il modello continua a preparare e consumare patch e rami normalmente."""
    principale, rami, delimitatori = percorso(cella)
    esigi(valori_patch is None or (iniziale and cella in ("000", "111") and passate == 1
                                  and valori_patch in ("zero", "token")), "politica diagnostica")
    esigi(model.feature_block() == 24 and model.aux == ((8, 0), (16, 1))
          and model.config.aux_reinjection == "rms" and model.config.image_value_embeds == "zero"
          and not model.training and not torch.is_grad_enabled(), "percorso diagnostico")
    esigi(model._image_features is None and model._aux_residuals is None and not model._armed, "stato iniziale")
    embed = model.language_model.get_input_embeddings()
    decoder = model.language_model.model
    native = embed.weight.detach()
    stato, attesi, audit = {}, {}, {}
    originali = {}
    n = len(model.reinjection_log)

    def registra(j, mod, args, out):
        esigi(j not in originali, "doppia proiezione")
        originali[j] = out.clone()

    def prima(mod, args, out):
        # _stage_images ha già depositato l'uscita di _encode_checked. Il passo con cache non la ripete.
        if model._image_features is None:
            return
        ids = args[0]
        pad = ids == PAD
        esigi(not stato and int((ids == START).sum()) == int((ids == END).sum()) == 1
              and set(model._aux_residuals) == {0, 1}, "prefill")
        esigi(ids.shape[0] == 1 and set(originali) == {0, 1} and
              all(torch.equal(originali[j], model._aux_residuals[j]) for j in (0, 1)), "origine residui")
        if iniziale:
            esigi(all(not torch.count_nonzero(v) for v in originali.values()), "residui iniziali")
            def rms(x):
                return float(x.float().square().mean().sqrt())
            audit.update(residui_nulli=True, principale_rms=rms(model._image_features),
                         pad_rms=rms(native[PAD]), nativi_rms=[rms(native[t]) for t in (START, END)],
                         delimitatori_rms=[rms(v) for v in model.vision_token_embeds])
        if not principale:
            model._image_features = native[PAD].expand_as(model._image_features).contiguous()
        model._aux_residuals = {j: v if rami[j] else torch.zeros_like(v)
                                for j, v in model._aux_residuals.items()}
        stato.update(pad=pad, attivo=True, originale=out, patch=model._image_features.to(out.dtype))

    def dopo(mod, args, out):
        if not stato.get("attivo"):
            return
        stato["attivo"] = False
        ids, pad = args[0], stato["pad"]
        esigi(model._image_features is None and set(model._armed) == {0, 1}
              and torch.equal(out[pad], stato["patch"]), "ordine _embed_hook")
        atteso = stato.pop("originale").clone()
        atteso[pad] = stato.pop("patch")
        for j, t in enumerate((START, END)):
            atteso[ids == t] = model.vision_token_embeds[j].to(out.dtype)
        esigi(torch.equal(out, atteso), "embedding appresi o posizioni estranee")
        if not delimitatori:
            out = out.clone()
            for t in (START, END):
                out[ids == t] = native[t]
                atteso[ids == t] = native[t]
        esigi(torch.equal(out, atteso), "delimitatori nativi")
        if cella in B.ASSETTI:
            audit.update(principale=principale, ramo8=rami[0], ramo16=rami[1], delimitatori=delimitatori)
            if cella == B.NULLO:
                audit["embedding"] = A.digest(out)
                audit["ids"] = A.digest(ids)
        audit["patch"] = int(pad.sum())
        if iniziale:
            audit["embedding"] = A.digest(out)
            audit["ids"] = A.digest(ids)
        return out

    def valori(mod, args, out):
        if not stato and model._image_features is not None:
            pad = args[0] == PAD
            esigi(not torch.count_nonzero(out[pad]), "value embedding")
            audit["value_zero"] = int(pad.sum())
            if valori_patch == "token":
                out = out.clone()
                out[pad] = mod.weight[PAD]
                return out

    def effettivi(mod, args, out):
        if not stato and model._image_features is not None:
            esigi("politica" not in audit, "prefill ripetuto")
            audit.update(verifica_valori(mod, args[0], out, valori_patch))

    def prima_ramo(j, mod, args, out):
        if j not in model._armed:
            return
        pos, residuo = model._armed[j]
        pad = stato["pad"]
        esigi(all(torch.equal(a, b) for a, b in zip(pos, pad.nonzero(as_tuple=True), strict=True)), "posizioni")
        h = out[0]
        attesi[j] = h.clone()
        originale = originali.pop(j)
        if not rami[j]:
            esigi(not torch.count_nonzero(residuo), "ramo attivo")
        else:
            esigi(torch.equal(residuo, originale), "residuo scambiato")
            x = h[pad].float()
            attesi[j][pad] = (x + x.square().mean(-1, keepdim=True).sqrt()*originale.float()).to(h.dtype)
        if iniziale:
            esigi(torch.equal(h, attesi[j]), "variazione prima dell'inserimento")

    def dopo_ramo(j, mod, args, out):
        if j in attesi:
            esigi(j not in model._armed and torch.equal(out[0], attesi.pop(j)), "somma RMS o posizioni estranee")
            audit[f"rms{j}"] = True
            if j == 1:
                # Fine del prefill. Un eventuale forward completo di controllo
                # ricostruirà maschere, embedding e residui da zero.
                esigi(audit["patch"] == audit["value_zero"] > 0 and not attesi, "patch e valori")
                esigi(not originali, "residuo non consumato")
                stato.clear()

    try:
        with ExitStack() as stack:
            stack.enter_context(embed.register_forward_hook(prima, prepend=True))
            stack.enter_context(embed.register_forward_hook(dopo))
            stack.enter_context(decoder.value_embeds.register_forward_hook(valori))
            if valori_patch is not None:
                stack.enter_context(decoder.value_embeds.register_forward_hook(effettivi))
            for b, j in model.aux:
                stack.enter_context(model.aux_projectors[str(b)].register_forward_hook(partial(registra, j)))
                layer = decoder.layers[j]
                stack.enter_context(layer.register_forward_hook(partial(prima_ramo, j), prepend=True))
                stack.enter_context(layer.register_forward_hook(partial(dopo_ramo, j)))
            yield audit
            if valori_patch is not None:
                esigi(audit["ids_valori"] == audit["ids"], "posizioni dei valori")
            esigi(not stato and audit["rms0"] and audit["rms1"]
                  and model.reinjection_log[n:] == [(0, audit["patch"]), (1, audit["patch"])]*passate,
                  "inserimento")
    finally:
        model._clear_staged()
        del model.reinjection_log[n:]


def prefill(model, batch):
    h, proj = A.stati(model, batch, True)
    return proj(h[:, -1:])[0, 0].float()


def collaudo(model, batch):
    """Confronto bit per bit sul medesimo percorso, compresa l'uscita per eccezione."""
    ref = prefill(model, batch)
    with intervento(model, "111"):
        esigi(torch.equal(ref, prefill(model, batch)), "completo")
    with intervento(model, "000") as audit:
        spento = prefill(model, batch)
    esigi(torch.equal(ref, prefill(model, batch)), "ripristino")
    class FineProva(Exception):
        pass
    def interrompi(*args):
        raise FineProva
    try:
        with intervento(model, "010"), model.language_model.model.layers[0].register_forward_hook(interrompi):
            prefill(model, batch)
    except FineProva:
        pass
    else:
        raise ValueError("eccezione non esercitata")
    esigi(torch.equal(ref, prefill(model, batch)), "ripristino dopo eccezione")
    return ref, spento, audit


def pilota(model, proc, piano, ingressi):
    c, _ = D.carica("C", piano)
    storici = {m: {p["id"]: p for p in D.predizioni(m) if p["condizione"] == V.NT} for m in "RC"}
    prove = []
    for r in piano["nt"][:2]:
        x = r["id"]
        batch = A.lotto(proc, ingressi[x, V.NT])
        spenti = []
        for m, adapter in (("R", model), ("C", c)):
            ref, spento, audit = collaudo(adapter, batch)
            g = A.osserva(adapter, batch, proc.tokenizer, 1, 1)
            A.riscontro(g, storici[m][x])
            prove.append(dict(id=x, modello=m, completo=A.decisione(ref), storico=g["decisioni"][0],
                              spento=A.decisione(spento), audit=audit))
            spenti.append(spento)
        esigi(torch.equal(*spenti), "000 diverso R/C")
    return prove


def neutre(model, proc, piano, ingressi, target, m):
    archivio = {p["id"]: p for p in D.predizioni(m) if p["condizione"] == V.NT}
    for j, r in enumerate(piano["nt"]):
        x = r["id"]
        batch = A.lotto(proc, ingressi[x, V.NT])
        snapshot = {k: v.clone() for k, v in batch.items()}
        for cella in r["celle"]:
            with intervento(model, cella) as audit:
                nll = A.condizionata(model, batch, target[x], verifica=j == 0)
            verifica = j == 0 and cella in ("000", "111")
            with intervento(model, cella, passate=2 if verifica else 1) as seconda:
                # Per 111 tutte le risposte storiche terminano già entro 8 decisioni.
                g = A.osserva(model, batch, proc.tokenizer, 8 if cella == "111" else r["limite"], 8,
                              verifica=verifica)
            esigi(audit == seconda and all(torch.equal(v, snapshot[k]) for k, v in batch.items()), "batch NT")
            if cella == "111":
                A.riscontro(g, archivio[x])
                esigi(g["eos"] and g["testo"] == archivio[x]["testo"], "arresto storico")
                g["archivio"] = D.impronta(archivio[x])
            yield dict(id=x, modello=m, cella=cella, libera=g, riferimento=nll, audit=audit,
                       griglia=batch["spatial_shapes"].tolist())


def solo_testo(piano, ingressi, target):
    lm, proc = D.carica("Violetto", piano)
    for j, r in enumerate(piano["nt"]):
        x = r["id"]
        batch = A.lotto(proc, ingressi[x, V.T])
        yield dict(id=x, modello="Violetto", cella="T",
                   riferimento=A.condizionata(lm, batch, target[x], vis=False, verifica=j == 0))
