/* Logica della revisione cieca dei conteggi, senza DOM: stato delle risposte, salvataggio, esportazione e importazione.
 * Ogni risposta è un conteggio intero (0, 1, 2, …) oppure «indeterminabile», mai entrambi; la nota è facoltativa.
 * La prima risposta salvata di ogni immagine resta fissata; le modifiche successive aggiornano l'ultima e si contano. */
(function (root) {
  "use strict";
  var FORMATO = "revisione-conteggio-avanzamento/1";
  var INTERO = /^[0-9]+$/;

  function adesso() { return new Date().toISOString(); }

  function nuovoStato(dati, ora) {
    return {formato: FORMATO, pacchetto: dati.pacchetto, creato: ora || adesso(), voci: {}};
  }

  /* Valori ripuliti: il conteggio scritto come intero senza zeri iniziali (resta com'è se non è un intero). */
  function pulisci(valori) {
    var c = String(valori.conteggio || "").trim();
    if (INTERO.test(c)) c = String(parseInt(c, 10));
    return {conteggio: c, indeterminabile: !!valori.indeterminabile, nota: String(valori.nota || "").trim()};
  }

  function valida(valori) {
    var v = pulisci(valori);
    if (v.indeterminabile && v.conteggio) return "Scegli un conteggio oppure «indeterminabile», non entrambi.";
    if (!v.indeterminabile && !INTERO.test(v.conteggio)) {
      return "Scrivi il conteggio come numero intero (0, 1, 2, …) oppure segna «indeterminabile».";
    }
    return "";
  }

  function uguali(a, b) {
    return a.conteggio === b.conteggio && a.indeterminabile === b.indeterminabile && a.nota === b.nota;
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
    var c = {totale: dati.voci.length, salvate: 0, indeterminabili: 0};
    dati.voci.forEach(function (v) {
      var r = stato.voci[v.id];
      if (!r) return;
      c.salvate += 1;
      if (r.ultima.valori.indeterminabile) c.indeterminabili += 1;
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
    var campi = ["id", "posizione", "domanda", "conteggio", "indeterminabile", "nota", "primo_conteggio",
                 "primo_indeterminabile", "primo_salvataggio", "ultimo_salvataggio", "modifiche"];
    function cella(x) { return String(x).replace(/[\t\r\n]+/g, " "); }
    var righe = [campi.join("\t")];
    dati.voci.forEach(function (v, i) {
      var r = stato.voci[v.id], u = r ? r.ultima.valori : null, p = r ? r.prima.valori : null;
      righe.push([v.id, i + 1, v.domanda, u ? u.conteggio : "", u ? Number(u.indeterminabile) : "", u ? u.nota : "",
                  p ? p.conteggio : "", p ? Number(p.indeterminabile) : "", r ? r.prima.ora : "", r ? r.ultima.ora : "",
                  r ? r.modifiche : ""].map(cella).join("\t"));
    });
    return righe.join("\n") + "\n";
  }

  /* Stato da un file esportato (o da un salvataggio locale), con i controlli di formato, pacchetto, ID e valori. */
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
      if (valida(r.prima.valori) || valida(r.ultima.valori)) throw new Error("risposta non valida nel file: " + id);
    });
    stato.voci = stato.voci || {};
    return stato;
  }

  root.RevisioneLogica = {FORMATO: FORMATO, nuovoStato: nuovoStato, pulisci: pulisci, valida: valida, uguali: uguali,
                          registra: registra, conteggi: conteggi, prossima: prossima, esporta: esporta, tsv: tsv,
                          importa: importa};
})(typeof window !== "undefined" ? window : this);
