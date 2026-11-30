/* Logica della revisione cieca, senza DOM: stato delle risposte, salvataggio, esportazione e importazione.
 * La prima risposta salvata di ogni immagine resta fissata; le modifiche successive aggiornano l'ultima e si contano. */
(function (root) {
  "use strict";
  var FORMATO = "revisione-cieca-avanzamento/1";

  function adesso() { return new Date().toISOString(); }

  function nuovoStato(dati, ora) {
    return {formato: FORMATO, pacchetto: dati.pacchetto, creato: ora || adesso(), voci: {}};
  }

  function pulisci(valori) {
    return {risposta: String(valori.risposta || "").trim(), incerto: !!valori.incerto,
            illeggibile: !!valori.illeggibile, nota: String(valori.nota || "").trim()};
  }

  function valida(valori) {
    var v = pulisci(valori);
    return !v.risposta && !v.illeggibile ? "Scrivi una risposta oppure segna «illeggibile»." : "";
  }

  function uguali(a, b) {
    return a.risposta === b.risposta && a.incerto === b.incerto && a.illeggibile === b.illeggibile && a.nota === b.nota;
  }

  function registra(stato, id, valori, ora) {
    var errore = valida(valori);
    if (errore) throw new Error(errore);
    var v = pulisci(valori), t = ora || adesso(), r = stato.voci[id];
    if (!r) {
      stato.voci[id] = {prima: {valori: v, ora: t}, ultima: {valori: v, ora: t}, modifiche: 0};
    } else if (!uguali(r.ultima.valori, v)) {
      r.ultima = {valori: v, ora: t};
      r.modifiche += 1;
    }
    return stato.voci[id];
  }

  function conteggi(stato, dati) {
    var c = {totale: dati.voci.length, salvate: 0, incerte: 0, illeggibili: 0};
    dati.voci.forEach(function (v) {
      var r = stato.voci[v.id];
      if (!r) return;
      c.salvate += 1;
      if (r.ultima.valori.incerto) c.incerte += 1;
      if (r.ultima.valori.illeggibile) c.illeggibili += 1;
    });
    return c;
  }

  /* Indice della prossima immagine senza risposta dopo `da` (in giro), oppure -1 se sono tutte salvate. */
  function prossima(stato, dati, da) {
    var n = dati.voci.length;
    for (var k = 1; k <= n; k++) {
      var i = (da + k) % n;
      if (!stato.voci[dati.voci[i].id]) return i;
    }
    return -1;
  }

  function esporta(stato, dati, dispositivo, ora) {
    var voci = dati.voci.map(function (v, i) {
      var r = stato.voci[v.id];
      return {id: v.id, posizione: i + 1, domanda: v.domanda, ultima: r ? r.ultima : null, prima: r ? r.prima : null,
              modifiche: r ? r.modifiche : 0};
    });
    return JSON.stringify({formato: FORMATO, pacchetto: dati.pacchetto, esportato: ora || adesso(),
                           conteggi: conteggi(stato, dati), dispositivo: dispositivo || {}, stato: stato, voci: voci},
                          null, 1);
  }

  function tsv(stato, dati) {
    var campi = ["id", "posizione", "domanda", "risposta", "incerto", "illeggibile", "nota", "prima_risposta",
                 "prima_incerto", "prima_illeggibile", "primo_salvataggio", "ultimo_salvataggio", "modifiche"];
    function cella(x) { return String(x).replace(/[\t\r\n]+/g, " "); }
    var righe = [campi.join("\t")];
    dati.voci.forEach(function (v, i) {
      var r = stato.voci[v.id], u = r ? r.ultima.valori : null, p = r ? r.prima.valori : null;
      righe.push([v.id, i + 1, v.domanda, u ? u.risposta : "", u ? Number(u.incerto) : "", u ? Number(u.illeggibile) : "",
                  u ? u.nota : "", p ? p.risposta : "", p ? Number(p.incerto) : "", p ? Number(p.illeggibile) : "",
                  r ? r.prima.ora : "", r ? r.ultima.ora : "", r ? r.modifiche : ""].map(cella).join("\t"));
    });
    return righe.join("\n") + "\n";
  }

  /* Stato da un file esportato (o da un salvataggio locale), con i controlli di formato, pacchetto e ID. */
  function importa(testo, dati) {
    var x = JSON.parse(testo);
    var stato = x && x.stato ? x.stato : x;
    if (!stato || stato.formato !== FORMATO) throw new Error("file non riconosciuto: serve il formato " + FORMATO);
    if (stato.pacchetto !== dati.pacchetto) throw new Error("il file è di un altro pacchetto (" + stato.pacchetto + ")");
    var noti = {};
    dati.voci.forEach(function (v) { noti[v.id] = true; });
    Object.keys(stato.voci || {}).forEach(function (id) {
      var r = stato.voci[id];
      if (!noti[id]) throw new Error("ID sconosciuto nel file: " + id);
      if (!r || !r.prima || !r.ultima || typeof r.modifiche !== "number") throw new Error("voce incompleta: " + id);
    });
    stato.voci = stato.voci || {};
    return stato;
  }

  root.RevisioneLogica = {FORMATO: FORMATO, nuovoStato: nuovoStato, pulisci: pulisci, valida: valida, uguali: uguali,
                          registra: registra, conteggi: conteggi, prossima: prossima, esporta: esporta, tsv: tsv,
                          importa: importa};
})(typeof window !== "undefined" ? window : this);
