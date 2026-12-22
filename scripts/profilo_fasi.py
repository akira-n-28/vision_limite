"""Osservazione temporanea, in un solo processo di misura del trainer o di inferenza.

Il percorso leggero raccoglie tempi di parete, picchi prima del reset e forme effettive.
Nel dettaglio gli intervalli annidati sono inclusivi. Gli eventi sullo stream corrente
misurano anche i vuoti fra kernel, non la somma del lavoro dei kernel. Nessun tensore
entra nel registro. Leggere gli eventi solo a finestra sincronizzata e chiusa.
"""
from contextlib import ExitStack
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import torch

import pilota1_addestramento as trainer
from limite_vl import generation, modeling, pilota1_dati, processing, train_utils


class Profilo(ExitStack):
    def __init__(self, device, dettaglio=False, traccia=None, confini=()):
        super().__init__()
        self.cuda = torch.device(device).type == "cuda"
        self.dettaglio = dettaglio
        self.traccia = traccia
        self.confini = confini
        self.passi = []
        self.tempi = []
        self.avvio = {}
        self.attivo = False
        self.agganciato = False
        self.operazioni = []

    def sincronizza(self):
        if self.cuda:
            torch.cuda.synchronize()

    def __enter__(self):
        super().__enter__()
        self.cronometra(pilota1_dati, "carica_png", avvio=True)
        for nome in ("prepara_ricetta", "modello_reale", "impronta", "salva_checkpoint", "predici_misurato"):
            self.cronometra(trainer, nome, avvio=True)
        if self.dettaglio:
            for obj, nomi in [(trainer, ("collate",)), (pilota1_dati, ("immagine",)),
                               (processing, ("image_to_patches",)), (generation, ("left_pad",)),
                               (train_utils, ("chunked_ce", "supervised_chunked_ce")),
                               (modeling, ("reinjection_sum",))]:
                for nome in nomi:
                    self.cronometra(obj, nome, cpu=nome in ("immagine", "image_to_patches", "collate", "left_pad"))
        return self

    def punto(self, cpu=False):
        ev = None
        if self.cuda and not cpu:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
        return perf_counter(), ev

    def cronometra(self, obj, nome, etichetta=None, *, cpu=False, avvio=False):
        originale = getattr(obj, nome)
        key = etichetta or nome

        @wraps(originale)
        def misura(*args, **kwargs):
            if avvio:
                start = perf_counter()
                risultato = originale(*args, **kwargs)
                self.avvio.setdefault(key, []).append(perf_counter() - start)
                return risultato
            if not self.attivo:
                return originale(*args, **kwargs)
            a = self.punto(cpu)
            try:
                return originale(*args, **kwargs)
            finally:
                self.intervallo(key, a, self.punto(cpu))

        self.enter_context(patch.object(obj, nome, misura))

    def intervallo(self, nome, a, b):
        self.tempi.append((self.riga, nome, a, b))

    def fase(self, nome):
        if self.dettaglio:
            ora = self.punto()
            self.intervallo(self.nome, self.inizio_fase, ora)
            self.nome, self.inizio_fase = nome, ora

    def aggancia(self, model, processor, opt):
        def gruppo(mod, args, kw):
            if self.attivo:
                pixel = kw["pixel_values"]
                self.riga["encoder"].append([*pixel.shape, str(pixel.dtype)])

        self.callback(model.vision.register_forward_pre_hook(gruppo, with_kwargs=True).remove)
        if not self.dettaglio:
            return

        def proiettore(mod, args, out):
            if self.attivo:
                self.riga["proiettori"].append([*args[0].shape, str(args[0].dtype), out.shape[0]])

        for key, module in model.projector_modules().items():
            self.callback(module.register_forward_hook(proiettore).remove)
            self.cronometra(module, "forward", "proiettore_" + str(key))
            self.cronometra(module, "shuffle", "shuffle")
        self.cronometra(processor, "encode", "processor", cpu=True)
        self.cronometra(model.vision, "forward", "encoder")
        self.cronometra(model.language_model.model, "forward", "decoder")
        self.cronometra(model.language_model, "_softcapped_logits", "testa")
        originale = model._encode_groups

        def gruppi(gruppi, lunghezze, *args, **kwargs):
            if self.attivo:
                self.riga.setdefault("gruppi", []).append([[lunghezze[i] for i in g] for g in gruppi])
            return originale(gruppi, lunghezze, *args, **kwargs)

        self.enter_context(patch.object(model, "_encode_groups", gruppi))
        for nome in ("_check_visual_tensors", "_check_placeholders", "_encode_checked", "_encode_groups"):
            self.cronometra(model, nome)
        if opt is not None:
            for key, part in getattr(opt, "ottimizzatori", {}).items():
                self.cronometra(part, "step", key)

    def inizio(self, step, model, processor, opt=None):
        if not self.agganciato:
            self.aggancia(model, processor, opt)
            self.agganciato = True
        if step == self.traccia:
            # Una sola traccia host per i conteggi (anche scalarizzazioni e copie).
            # La traccia è esclusa dalle stime della velocità.
            self.prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
            self.prof.start()
        self.riga = {"passo": step, "encoder": [], "proiettori": [], "fasi": {}}
        self.passi.append(self.riga)
        if not step or step in self.confini:
            self.sincronizza()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self.attivo = True
        self.t0 = perf_counter()
        if len(self.passi) == 1:
            self.origine = self.t0
        self.riga["inizio_s"] = self.t0 - self.origine
        if self.dettaglio:
            self.nome, self.inizio_fase = "esempi", self.punto()

    def picco_dati(self):
        self.riga["dati_allocati"] = torch.cuda.max_memory_allocated()
        self.riga["dati_riservati"] = torch.cuda.max_memory_reserved()
        self.riga["residenti_dopo_dati"] = torch.cuda.memory_allocated()

    def fine(self):
        if self.riga["passo"] + 1 in self.confini:
            self.sincronizza()
        self.fase("fine")
        self.attivo = False
        self.riga["s"] = perf_counter() - self.t0
        if self.cuda:
            self.riga["allocati"] = max(self.riga.get("dati_allocati", 0), torch.cuda.max_memory_allocated())
            self.riga["riservati"] = max(self.riga.get("dati_riservati", 0), torch.cuda.max_memory_reserved())
        if self.riga["passo"] == self.traccia:
            self.prof.stop()
            self.operazioni = [dict(nome=x.key, forme=x.input_shapes, n=x.count, self_cpu_us=x.self_cpu_time_total,
                                    self_device_us=x.self_device_time_total)
                               for x in self.prof.key_averages(group_by_input_shape=True)
                               if x.key.startswith(("aten::", "cuda"))]
            del self.prof

    def risultati(self):
        self.sincronizza()
        for row, key, (t0, a), (t1, b) in self.tempi:
            slot = row["fasi"].setdefault(key, {"n": 0, "host_ms": 0.})
            slot["n"] += 1
            slot["host_ms"] += (t1 - t0) * 1000
            if a is not None:
                slot["stream_ms"] = slot.get("stream_ms", 0.) + a.elapsed_time(b)
        self.tempi.clear()
        return {"passi": self.passi, "avvio_s": self.avvio, "traccia": self.traccia, "operazioni": self.operazioni}
