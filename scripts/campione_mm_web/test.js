/* Autotest della galleria: casi condivisi del correttore (gli stessi di mm_correttore.CASI_CONDIVISI), gold accettati
 * dalla propria regola, sorgenti delle formule con la stessa scrittura del gold, gold diversi nelle coppie e percorso
 * dell'interfaccia con un DOM finto (jsc/ambiente.js). */
(function (root) {
  "use strict";
  function esegui(amb) {
    var L = root.CampioneLogica, esiti = [];
    var es = root.CAMPIONE.esempi, sol = root.SOLUZIONI;
    function check(nome, ok, dettaglio) { esiti.push({nome: nome, ok: !!ok, dettaglio: ok ? "" : (dettaglio || "")}); }
    var casi = root.CASI_CORRETTORE || [];
    check("casi del correttore presenti", casi.length >= 30, String(casi.length));
    casi.forEach(function (c, i) {
      var r = L.valuta(c.tipo, c.risposta, c.gold, c.opzioni, c.contesto);
      check("caso " + i + " " + c.tipo + " " + JSON.stringify(c.risposta), r.esito === c.atteso, r.esito + " invece di " + c.atteso);
    });
    es.forEach(function (e) {
      var s = sol[e.id];
      var r = L.valuta(s.tipo_risposta, s.gold, s.gold, s.opzioni, s.contesto);
      check(e.id + " gold accettato dalla sua regola", r.esito === "corretto", r.esito + " " + r.motivo);
      if (s.sorgente && s.compito === "formule/trascrizione")
        check(e.id + " sorgente con la stessa scrittura del gold", L.stessaScrittura(s.sorgente, s.gold), s.sorgente);
      if (s.coppia) {
        var o = sol[s.compagno];
        var x = L.valuta(s.tipo_risposta, o.gold, s.gold, s.opzioni, s.contesto);
        check(e.id + " gold della coppia diversi per la regola", x.esito !== "corretto", s.gold + " / " + o.gold);
        check(e.id + " coppia nello stesso split", o.split === s.split && o.compagno === e.id);
      }
    });
    if (amb.documento) {
      var memoria = {d: {}, getItem: function (k) { return this.d[k] || null; }, setItem: function (k, v) { this.d[k] = v; }};
      var usciti = [];
      var app = root.CampioneApp.avvia({documento: amb.documento, memoria: memoria,
        scarica: function (n, t) { usciti.push([n, t]); }, appunti: function (t) { usciti.push(["appunti", t]); },
        orologio: function () { return "2026-12-03T00:00:00Z"; }});
      var $ = function (id) { return amb.documento.getElementById(id); };
      var e0 = app.corrente();
      check("primo esempio mostrato", $("titolo-voce").textContent.indexOf(e0.id) === 0, $("titolo-voce").textContent);
      check("gold nascosto prima della risposta", $("soluzione").hidden === true);
      $("salva").click();
      check("risposta vuota rifiutata", $("messaggio").className === "errore" && $("soluzione").hidden);
      $("risposta").value = sol[e0.id].gold;
      $("salva").click();
      check("gold mostrato dopo la risposta", !$("soluzione").hidden && $("gold").textContent === sol[e0.id].gold);
      check("esito corretto per il gold", $("esito").innerHTML.indexOf(">corretto<") >= 0, $("esito").innerHTML);
      $("risposta").value = "zzz";
      $("salva").click();
      var v = app.stato().voci[e0.id];
      check("la prima risposta resta e la modifica si conta", v.risposta === sol[e0.id].gold && v.modificata_dopo_gold === 1);
      $("segno-illeggibile").checked = true;
      $("nota").value = "prova";
      $("segnala").click();
      check("segnalazione registrata", app.stato().voci[e0.id].segni.illeggibile === true);
      $("scarica-json").click();
      var js = JSON.parse(usciti[usciti.length - 1][1]);
      var riga = js.righe.filter(function (r) { return r.id === e0.id; })[0];
      check("JSON con risposta, esito e segnalazione", riga.segni[0] === "illeggibile" && riga.esito_regola === "corretto"
        && js.righe.length === es.length);
      $("scarica-tsv").click();
      check("TSV con una riga per esempio", usciti[usciti.length - 1][1].trim().split("\n").length === es.length + 1);
      $("copia-segnalati").click();
      check("ID segnalati copiati", usciti[usciti.length - 1][1].indexOf(e0.id + "\t") === 0);
      var st = L.importa(JSON.stringify(js), root.CAMPIONE.meta);
      check("importazione del JSON esportato", st.voci[e0.id].nota === "prova");
      $("succ").click();
      check("successivo", app.corrente().id !== e0.id);
      $("filtro").value = "segnalati";
      $("filtro").dispatchEvent({type: "change"});
      check("filtro dei segnalati", app.corrente().id === e0.id);
      $("filtro").value = "tutti";
      $("filtro").dispatchEvent({type: "change"});
      $("scheda-formule").click();
      check("scheda delle formule", app.corrente().famiglia === "formule");
      $("scheda-tutti").click();
      var p = es.filter(function (e) { return sol[e.id].coppia && sol[e.id].variante === "a" && e.id !== e0.id
        && sol[e.id].compagno !== e0.id; })[0];
      check("almeno una coppia nel pacchetto", !!p);
      if (p) {
        app.vaiId(p.id);
        $("risposta").value = "x";
        $("salva").click();
        check("confronto chiuso finché manca l'altra risposta", $("coppia").innerHTML.indexOf("si apre quando") >= 0
          && $("coppia").innerHTML.indexOf(sol[p.id].compagno) < 0);
        app.vaiId(sol[p.id].compagno);
        $("non-so").checked = true;
        $("salva").click();
        check("confronto della coppia aperto", $("coppia").innerHTML.indexOf("pixel cambiati") >= 0);
      }
      check("stato salvato in memoria", memoria.getItem("campione-mm:" + root.CAMPIONE.meta.pacchetto) !== null);
    }
    amb.fine(esiti);
  }
  root.CampioneTest = {esegui: esegui};
})(this);
