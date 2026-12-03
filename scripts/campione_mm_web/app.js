/* Interfaccia della galleria: un esempio alla volta con immagine a risoluzione nativa e domanda; la risposta si salva,
 * poi compaiono gold, esito secondo la regola e dettagli. Memoria, scaricamento, appunti e orologio si possono
 * sostituire (test.js). */
(function (root) {
  "use strict";
  var L = root.CampioneLogica;
  var NOMI_FAMIGLIA = {grafici: "grafici", formule: "formule", pagine: "tabelle e pagine"};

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

  function esc(s) {
    return String(s === null || s === undefined ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function avvia(opz) {
    opz = opz || {};
    var doc = opz.documento || root.document;
    var dati = opz.dati || root.CAMPIONE;
    var soluzioni = opz.soluzioni || root.SOLUZIONI;
    var memoria = opz.memoria || root.localStorage;
    var scarica = opz.scarica || scaricaFile;
    var appunti = opz.appunti || function (testo) {
      if (root.navigator && root.navigator.clipboard) return root.navigator.clipboard.writeText(testo);
    };
    var orologio = opz.orologio || function () { return new Date().toISOString(); };
    var $ = function (id) { return doc.getElementById(id); };
    var chiave = "campione-mm:" + dati.meta.pacchetto;
    var famiglia = "", filtro = "tutti", corrente = 0, stato;

    function messaggio(testo, tipo) { $("messaggio").textContent = testo; $("messaggio").className = tipo || ""; }

    function carica() {
      var testo = null;
      try { testo = memoria.getItem(chiave); } catch (e) { testo = null; }
      if (!testo) return L.nuovoStato(dati.meta, orologio());
      try { return L.importa(testo, dati.meta); } catch (e) { return L.nuovoStato(dati.meta, orologio()); }
    }

    function salva() {
      try { memoria.setItem(chiave, JSON.stringify(stato)); } catch (e) {
        messaggio("Il browser non salva in memoria: scarica il JSON per non perdere le risposte.", "errore");
      }
    }

    function visibili() {
      return dati.esempi.filter(function (e) {
        if (famiglia && e.famiglia !== famiglia) return false;
        var v = stato.voci[e.id];
        if (filtro === "da-fare") return !v || v.gold_visto === null;
        if (filtro === "segnalati") return v && Object.keys(v.segni || {}).length > 0;
        return true;
      });
    }

    function aggiornaTesta() {
      var c = L.conteggi(stato, dati.esempi, soluzioni);
      var parti = Object.keys(c.per_famiglia).map(function (f) {
        var x = c.per_famiglia[f];
        return NOMI_FAMIGLIA[f] + " " + x.risposte + "/" + x.totale;
      });
      $("avanzamento").textContent = "Risposte " + c.risposte + "/" + c.totale + " (" + parti.join(", ") + "); corrette secondo la regola " +
        c.corrette + ", non so " + c.non_so + ", segnalati " + c.segnalati + ".";
      var s = L.segnalati(stato);
      $("lista-segnalati").textContent = s.length ? "Segnalati: " + s.map(function (id) {
        return id + " (" + Object.keys(stato.voci[id].segni).join(", ").replace("gold_errato", "gold errato") + ")";
      }).join("; ") : "Nessun esempio segnalato.";
      ["tutti", "grafici", "formule", "pagine"].forEach(function (f) {
        var b = $("scheda-" + f);
        if (b) b.className = (famiglia === (f === "tutti" ? "" : f)) ? "attiva" : "";
      });
    }

    function mostraSoluzione(e, v) {
      var s = soluzioni[e.id];
      $("soluzione").hidden = false;
      $("gold").textContent = s.gold;
      var es = L.esitoVoce(stato, e.id, s);
      var tua = v.non_so ? "non so" : v.risposta;
      $("esito").innerHTML = "La tua risposta: <code>" + esc(tua) + "</code> &rarr; secondo la regola (" + esc(s.tipo_risposta) +
        "): <span class=\"" + (es.esito === "corretto" ? "si" : "no") + "\">" + esc(es.esito) + "</span>" +
        (es.motivo ? " (" + esc(es.motivo) + ")" : "") +
        (v.modificata_dopo_gold ? " &middot; modificata dopo il gold " + v.modificata_dopo_gold + " volte (vale la prima)" : "");
      $("dettagli").textContent = "Split " + s.split + " (" + s.condizione + "), stile " + s.stile + (s.stile_nuovo ?
        " (assente dall'addestramento)" : "") + "; compito " + s.compito + (s.strato ? " / " + s.strato : "") +
        "; " + s.token_visivi + " token visivi; cifre e maiuscole alte almeno " + s.min_cifre_maiuscole_px + " px.";
      $("sorgente").textContent = s.sorgente ? "Sorgente data a mathtext: " + s.sorgente : "";
      if (!s.coppia) { $("coppia").innerHTML = ""; return; }
      var altra = stato.voci[s.compagno];
      if (!altra || altra.gold_visto === null) {
        $("coppia").innerHTML = "<p class=\"nota-piccola\">Questo esempio fa parte di una coppia con una sola modifica: il " +
          "confronto si apre quando avrai risposto anche all'altra variante.</p>";
        return;
      }
      var so = soluzioni[s.compagno];
      var a = s.variante === "a" ? e.id : s.compagno, b = s.variante === "a" ? s.compagno : e.id;
      var img = function (id) {
        var x = dati.esempi.filter(function (q) { return q.id === id; })[0];
        return x ? x.immagine : "";
      };
      $("coppia").innerHTML = "<p><strong>Coppia " + esc(a) + " / " + esc(b) + "</strong>: " + esc(s.modifica) +
        ". Gold " + esc(a) + " <code>" + esc(s.variante === "a" ? s.gold : so.gold) + "</code>, " + esc(b) + " <code>" +
        esc(s.variante === "a" ? so.gold : s.gold) + "</code>.</p><div class=\"coppia-immagini\">" +
        "<figure><img src=\"" + esc(img(a)) + "\" alt=\"\"><figcaption>" + esc(a) + "</figcaption></figure>" +
        "<figure><img src=\"" + esc(img(b)) + "\" alt=\"\"><figcaption>" + esc(b) + "</figcaption></figure>" +
        "<figure><img src=\"" + esc(s.differenza) + "\" alt=\"\"><figcaption>pixel cambiati (magenta)</figcaption></figure></div>";
    }

    function mostra() {
      var lista = visibili();
      aggiornaTesta();
      if (!lista.length) {
        $("titolo-voce").textContent = "Nessun esempio con questo filtro.";
        $("figura").src = ""; $("domanda").textContent = ""; $("soluzione").hidden = true;
        $("posizione").textContent = "0/0";
        return;
      }
      corrente = Math.max(0, Math.min(corrente, lista.length - 1));
      var e = lista[corrente], v = L.voce(stato, e.id);
      $("posizione").textContent = (corrente + 1) + "/" + lista.length;
      $("titolo-voce").textContent = e.id + " · " + NOMI_FAMIGLIA[e.famiglia];
      $("figura").src = e.immagine;
      $("figura").style.width = $("zoom").checked ? (2 * e.larghezza) + "px" : e.larghezza + "px";
      $("dimensioni").textContent = e.larghezza + "×" + e.altezza + " px, come le vede l'encoder" +
        ($("zoom").checked ? " (qui ingrandite ×2)" : " (un pixel dell'immagine per pixel CSS)") + ".";
      $("domanda").textContent = e.domanda;
      $("risposta").value = v.gold_visto !== null ? (v.risposta_dopo_gold !== undefined ? (v.risposta_dopo_gold || "") :
        (v.risposta || "")) : "";
      $("non-so").checked = !!v.non_so;
      L.SEGNI.forEach(function (s) { $("segno-" + s).checked = !!(v.segni && v.segni[s]); });
      $("nota").value = v.nota || "";
      $("stato-segno").textContent = v.segnata ? "segnalazione salvata" : "";
      messaggio("");
      if (v.gold_visto !== null) mostraSoluzione(e, v); else { $("soluzione").hidden = true; $("coppia").innerHTML = ""; }
    }

    function esempioCorrente() { return visibili()[corrente]; }

    function rispondi() {
      var e = esempioCorrente();
      if (!e) return;
      var r = L.salvaRisposta(stato, e.id, $("risposta").value, $("non-so").checked, orologio());
      if (!r.ok) { messaggio(r.motivo, "errore"); return; }
      salva();
      mostra();
      messaggio("Risposta salvata.", "ok");
    }

    function segnala() {
      var e = esempioCorrente();
      if (!e) return;
      var segni = {};
      L.SEGNI.forEach(function (s) { segni[s] = $("segno-" + s).checked; });
      L.segna(stato, e.id, segni, $("nota").value, orologio());
      salva();
      aggiornaTesta();
      $("stato-segno").textContent = "segnalazione salvata";
    }

    function vai(passo) { corrente += passo; mostra(); }

    function vaiId(id) {
      id = (id || "").trim().toUpperCase();
      famiglia = ""; filtro = "tutti"; $("filtro").value = "tutti";
      var lista = visibili();
      for (var i = 0; i < lista.length; i++) if (lista[i].id === id) { corrente = i; mostra(); return true; }
      messaggio("ID " + id + " non trovato.", "errore");
      return false;
    }

    stato = carica();
    $("meta").textContent = "Pacchetto " + dati.meta.pacchetto + (dati.meta.job ? ", job " + dati.meta.job : "") +
      ", commit " + dati.meta.commit + ", " + dati.meta.esempi + " esempi, esito della preparazione: " + dati.meta.esito + ".";
    ["tutti", "grafici", "formule", "pagine"].forEach(function (f) {
      $("scheda-" + f).addEventListener("click", function () { famiglia = f === "tutti" ? "" : f; corrente = 0; mostra(); });
    });
    $("filtro").addEventListener("change", function () { filtro = $("filtro").value; corrente = 0; mostra(); });
    $("prec").addEventListener("click", function () { vai(-1); });
    $("succ").addEventListener("click", function () { vai(1); });
    $("vai").addEventListener("keydown", function (ev) { if (ev.key === "Enter") { ev.preventDefault(); vaiId($("vai").value); } });
    $("zoom").addEventListener("change", mostra);
    $("salva").addEventListener("click", rispondi);
    $("risposta").addEventListener("keydown", function (ev) { if (ev.key === "Enter") { ev.preventDefault(); rispondi(); } });
    $("segnala").addEventListener("click", segnala);
    $("scarica-json").addEventListener("click", function () {
      scarica("revisione-" + dati.meta.pacchetto + ".json", L.esporta(stato, dati.esempi, soluzioni), "application/json");
    });
    $("scarica-tsv").addEventListener("click", function () {
      scarica("revisione-" + dati.meta.pacchetto + ".tsv", L.tsv(stato, dati.esempi, soluzioni), "text/tab-separated-values");
    });
    $("copia-segnalati").addEventListener("click", function () {
      var testo = L.segnalati(stato).map(function (id) {
        var v = stato.voci[id];
        return id + "\t" + Object.keys(v.segni).join(",") + "\t" + (v.nota || "");
      }).join("\n");
      appunti(testo);
      messaggio("Copiati " + L.segnalati(stato).length + " ID segnalati.", "ok");
    });
    $("importa").addEventListener("change", function (ev) {
      var f = ev.target.files && ev.target.files[0];
      if (!f) return;
      var lettore = new root.FileReader();
      lettore.onload = function () {
        try { stato = L.importa(String(lettore.result), dati.meta); salva(); mostra(); messaggio("Importato.", "ok"); }
        catch (e) { messaggio("Importazione non riuscita: " + e.message, "errore"); }
      };
      lettore.readAsText(f);
    });
    if (doc.addEventListener) doc.addEventListener("keydown", function (ev) {
      var t = ev.target && ev.target.tagName;
      if (t === "INPUT" || t === "SELECT" || t === "TEXTAREA") return;
      if (ev.key === "ArrowLeft") vai(-1);
      if (ev.key === "ArrowRight") vai(1);
    });
    mostra();
    return {stato: function () { return stato; }, vai: vai, vaiId: vaiId, rispondi: rispondi, segnala: segnala,
      corrente: esempioCorrente};
  }

  root.CampioneApp = {avvia: avvia};
})(this);
