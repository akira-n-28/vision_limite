/* Interfaccia della revisione cieca dei conteggi: un'immagine alla volta, con la sola domanda, il campo del conteggio
 * e il segno «indeterminabile». Memoria, scaricamento, conferme e orologio si possono sostituire (verifica.html). */
(function (root) {
  "use strict";
  var L = root.RevisioneLogica;

  function scaricaFile(nome, testo, tipo) {
    var blob = new Blob([testo], {type: tipo + ";charset=utf-8"});
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = nome;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(url); a.parentNode.removeChild(a); }, 0);
  }

  function avvia(opz) {
    opz = opz || {};
    var doc = opz.documento || root.document;
    var dati = opz.dati || root.REVISIONE_DATI;
    var memoria = opz.memoria || root.localStorage;
    var scarica = opz.scarica || scaricaFile;
    var conferma = opz.conferma || function (testo) { return root.confirm(testo); };
    var orologio = opz.orologio || function () { return new Date().toISOString(); };
    var nomeMemoria = "revisione-conteggio:" + dati.pacchetto;
    var $ = function (id) { return doc.getElementById(id); };
    var stato, i = 0;

    function messaggio(testo, tipo) {
      $("messaggio").textContent = testo;
      $("messaggio").className = tipo || "";
    }

    function carica() {
      var testo = null;
      try { testo = memoria.getItem(nomeMemoria); } catch (e) { testo = null; }
      if (!testo) return L.nuovoStato(dati, orologio());
      try { return L.importa(testo, dati); } catch (e) {
        messaggio("Il salvataggio di questo browser non si legge (" + e.message + "): si riparte da zero.", "errore");
        return L.nuovoStato(dati, orologio());
      }
    }

    function memorizza() {
      try { memoria.setItem(nomeMemoria, JSON.stringify(stato)); return true; } catch (e) {
        messaggio("Il browser non permette di salvare qui: esporta spesso i risultati (" + e.message + ").", "errore");
        return false;
      }
    }

    function campi() {
      return {conteggio: $("conteggio").value, indeterminabile: $("indeterminabile").checked, nota: $("nota").value};
    }

    function riempi(v) {
      $("conteggio").value = v ? v.conteggio : "";
      $("indeterminabile").checked = v ? v.indeterminabile : false;
      $("nota").value = v ? v.nota : "";
    }

    function nonSalvata() {
      var r = stato.voci[dati.voci[i].id], v = L.pulisci(campi());
      return r ? !L.uguali(r.ultima.valori, v) : !!(v.conteggio || v.indeterminabile || v.nota);
    }

    function avanzamento() {
      var c = L.conteggi(stato, dati);
      $("avanzamento").textContent = "Immagine " + (i + 1) + " di " + c.totale + " · salvate " + c.salvate +
        " · indeterminabili " + c.indeterminabili;
      $("fine").hidden = c.salvate < c.totale;
    }

    function mostra(k) {
      i = k;
      var v = dati.voci[i], r = stato.voci[v.id];
      $("figura").src = v.immagine;
      $("figura").alt = "Immagine " + v.id;
      $("id-immagine").textContent = v.id;
      $("domanda").textContent = v.domanda;
      riempi(r ? r.ultima.valori : null);
      $("stato-voce").textContent = !r ? "Non ancora salvata." : "Salvata" +
        (r.modifiche ? ", modificata " + r.modifiche + (r.modifiche === 1 ? " volta" : " volte") +
         " dopo la prima risposta, che resta registrata." : ".");
      avanzamento();
      messaggio("", "");
      if (!opz.senzaFuoco && $("conteggio").focus) $("conteggio").focus();
    }

    function salva() {
      var errore = L.valida(campi());
      if (errore) { messaggio(errore, "errore"); return false; }
      L.registra(stato, dati.voci[i].id, campi(), orologio());
      memorizza();
      var k = L.prossima(stato, dati, i);
      mostra(k >= 0 ? k : i);
      if (k < 0) messaggio("Tutte le immagini hanno una risposta: puoi esportare i risultati.", "ok");
      return true;
    }

    function vai(k) {
      if (k < 0 || k >= dati.voci.length || k === i) return false;
      if (nonSalvata() && !conferma("In questa immagine ci sono modifiche non salvate: lasciarle?")) return false;
      mostra(k);
      return true;
    }

    function marca() { return orologio().replace(/[:.]/g, "-"); }

    function dispositivo() {
      return {devicePixelRatio: root.devicePixelRatio || null,
              userAgent: root.navigator ? root.navigator.userAgent : null};
    }

    function esportaJson() {
      scarica("revisione-conteggio_" + dati.pacchetto + "_" + marca() + ".json",
              L.esporta(stato, dati, dispositivo(), orologio()), "application/json");
    }

    function esportaTsv() {
      scarica("revisione-conteggio_" + dati.pacchetto + "_" + marca() + ".tsv", L.tsv(stato, dati),
              "text/tab-separated-values");
    }

    function importaTesto(testo) {
      var nuovo = L.importa(testo, dati);
      if (Object.keys(stato.voci).length && !conferma("Sostituire le risposte salvate in questo browser con quelle del file?")) {
        return false;
      }
      stato = nuovo;
      memorizza();
      mostra(Math.max(0, L.prossima(stato, dati, dati.voci.length - 1)));
      return true;
    }

    function invio(e) {
      if (e.key === "Enter") {
        if (e.preventDefault) e.preventDefault();
        salva();
      }
    }

    var ascoltatori = [];
    function ascolta(id, tipo, fn) {
      $(id).addEventListener(tipo, fn);
      ascoltatori.push([id, tipo, fn]);
    }

    stato = carica();
    ascolta("salva", "click", salva);
    ascolta("precedente", "click", function () { vai(i - 1); });
    ascolta("successiva", "click", function () { vai(i + 1); });
    ascolta("prossima", "click", function () {
      var k = L.prossima(stato, dati, i);
      if (k >= 0) vai(k);
    });
    ascolta("conteggio", "keydown", invio);
    ascolta("indeterminabile", "change", function () {
      if ($("indeterminabile").checked) $("conteggio").value = "";
    });
    ascolta("nota", "keydown", invio);
    ascolta("esporta-json", "click", esportaJson);
    ascolta("esporta-tsv", "click", esportaTsv);
    ascolta("importa", "change", function (e) {
      var file = e.target.files && e.target.files[0];
      if (!file) return;
      var lettore = new FileReader();
      lettore.onload = function () {
        try {
          if (importaTesto(String(lettore.result))) messaggio("Risposte riprese dal file.", "ok");
        } catch (err) {
          messaggio("Importazione non riuscita: " + err.message, "errore");
        }
        e.target.value = "";
      };
      lettore.readAsText(file);
    });
    mostra(Math.max(0, L.prossima(stato, dati, dati.voci.length - 1)));
    function ferma() {
      ascoltatori.forEach(function (a) { $(a[0]).removeEventListener(a[1], a[2]); });
      ascoltatori = [];
    }
    return {salva: salva, vai: vai, indice: function () { return i; }, stato: function () { return stato; },
            esportaJson: esportaJson, esportaTsv: esportaTsv, importaTesto: importaTesto, ferma: ferma};
  }

  root.RevisioneApp = {avvia: avvia};
})(typeof window !== "undefined" ? window : this);
