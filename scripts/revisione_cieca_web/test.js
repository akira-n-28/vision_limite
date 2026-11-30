/* Autotest della revisione cieca, sui dati veri. Gira in verifica.html (browser) e fuori dal browser (jsc, con un DOM
 * finto). Usa una memoria finta, non scarica file e non tocca il lavoro salvato in index.html. */
(function (root) {
  "use strict";
  var L = root.RevisioneLogica, A = root.RevisioneApp;
  var ID = /^[ACDEFHJKMNPQRTUVWXY3479]{5}$/;

  function memoriaFinta() {
    var m = {};
    return {getItem: function (k) { return Object.prototype.hasOwnProperty.call(m, k) ? m[k] : null; },
            setItem: function (k, v) { m[k] = String(v); }, removeItem: function (k) { delete m[k]; }};
  }

  function esegui(amb) {
    var doc = amb.documento, dati = root.REVISIONE_DATI, esiti = [], n = dati.voci.length;
    var $ = function (id) { return doc.getElementById(id); };
    function ok(nome, cond, dettaglio) { esiti.push({nome: nome, ok: !!cond, dettaglio: dettaglio || ""}); }
    function scrivi(v) {
      $("risposta").value = v.risposta || "";
      $("incerto").checked = !!v.incerto;
      $("illeggibile").checked = !!v.illeggibile;
      $("nota").value = v.nota || "";
    }
    var t = 0;
    function orologio() { t += 1; return new Date(Date.UTC(2026, 0, 1) + 1000 * t).toISOString(); }
    var scaricati = [], risposta = true;
    function avvia(mem) {
      return A.avvia({documento: doc, dati: dati, memoria: mem, orologio: orologio, senzaFuoco: true,
                      scarica: function (nome, testo, tipo) { scaricati.push({nome: nome, testo: testo, tipo: tipo}); },
                      conferma: function () { return risposta; }});
    }

    // dati mostrati: solo ID, immagine e domanda
    var ids = {}, campi = true, percorsi = true, formati = true;
    dati.voci.forEach(function (v) {
      ids[v.id] = true;
      campi = campi && Object.keys(v).sort().join(",") === "domanda,id,immagine";
      percorsi = percorsi && v.immagine === "immagini/" + v.id + ".png";
      formati = formati && ID.test(v.id) && typeof v.domanda === "string" && v.domanda.length > 0;
    });
    ok("dati: " + n + " immagini con ID diversi", n > 0 && Object.keys(ids).length === n);
    ok("dati: solo i campi id, immagine e domanda", campi && Object.keys(dati).sort().join(",") === "formato,pacchetto,voci");
    ok("dati: percorsi fatti del solo ID (immagini/<ID>.png)", percorsi);
    ok("dati: ID opachi di 5 caratteri e domande non vuote", formati);

    var mem = memoriaFinta(), app = avvia(mem);
    ok("avvio: prima immagine e sua domanda", app.indice() === 0 && $("domanda").textContent === dati.voci[0].domanda
       && String($("figura").src).slice(-dati.voci[0].immagine.length) === dati.voci[0].immagine);
    scrivi({});
    $("salva").click();
    ok("risposta vuota rifiutata", $("messaggio").className === "errore" && !app.stato().voci[dati.voci[0].id]);
    scrivi({risposta: "prova uno"});
    $("salva").click();
    var r0 = app.stato().voci[dati.voci[0].id];
    ok("salva: risposta registrata e immagine successiva", r0 && r0.prima.valori.risposta === "prova uno" && app.indice() === 1
       && JSON.parse(mem.getItem("revisione-cieca:" + dati.pacchetto)).voci[dati.voci[0].id]);
    scrivi({risposta: "prova due", incerto: true});
    amb.tasto($("risposta"), "Enter");
    var r1 = app.stato().voci[dati.voci[1].id];
    ok("Invio salva, con «incerto»", r1 && r1.ultima.valori.incerto && app.indice() === 2);
    scrivi({illeggibile: true, nota: "segni troppo piccoli"});
    $("salva").click();
    var r2 = app.stato().voci[dati.voci[2].id];
    ok("«illeggibile» senza risposta, con nota", r2 && r2.ultima.valori.illeggibile && r2.ultima.valori.risposta === ""
       && r2.ultima.valori.nota === "segni troppo piccoli");
    $("precedente").click();
    ok("precedente: i campi mostrano quanto salvato", app.indice() === 2 && $("illeggibile").checked
       && $("nota").value === "segni troppo piccoli");
    app.vai(0);
    scrivi({risposta: "prova uno corretta"});
    $("salva").click();
    r0 = app.stato().voci[dati.voci[0].id];
    ok("modifica: la prima risposta resta, l'ultima cambia, le modifiche si contano",
       r0.prima.valori.risposta === "prova uno" && r0.ultima.valori.risposta === "prova uno corretta" && r0.modifiche === 1);
    var qui = app.indice();
    scrivi({risposta: "non salvata"});
    risposta = false;
    $("successiva").click();
    ok("modifiche non salvate: se non confermi resti sull'immagine", app.indice() === qui);
    risposta = true;
    $("successiva").click();
    ok("modifiche non salvate: se confermi passi alla successiva", app.indice() === (qui + 1) % n || n === 1);
    app.esportaJson();
    var esportato = scaricati.length ? JSON.parse(scaricati[scaricati.length - 1].testo) : null;
    ok("esportazione JSON", esportato && esportato.formato === L.FORMATO && esportato.pacchetto === dati.pacchetto
       && esportato.voci.length === n && esportato.conteggi.salvate === 3 && /\.json$/.test(scaricati[scaricati.length - 1].nome));
    app.esportaTsv();
    var righe = scaricati[scaricati.length - 1].testo.trim().split("\n");
    ok("esportazione TSV: intestazione e una riga per immagine", righe.length === n + 1
       && righe[0].split("\t").indexOf("prima_risposta") >= 0);
    app.ferma();

    var app2 = avvia(memoriaFinta());
    app2.importaTesto(JSON.stringify(esportato));
    ok("importazione: stesse risposte e ripresa dalla prima senza risposta", L.conteggi(app2.stato(), dati).salvate === 3
       && app2.stato().voci[dati.voci[0].id].modifiche === 1 && app2.indice() === (n > 3 ? 3 : 0));
    var estraneo = JSON.parse(JSON.stringify(esportato));
    estraneo.stato.pacchetto = "altro";
    var rifiutato = false;
    try { app2.importaTesto(JSON.stringify(estraneo)); } catch (e) { rifiutato = true; }
    ok("importazione: un file di un altro pacchetto è rifiutato", rifiutato);
    app2.ferma();

    var app3 = avvia(mem);
    ok("ripresa dalla memoria del browser", L.conteggi(app3.stato(), dati).salvate === 3 && app3.indice() === (n > 3 ? 3 : 0));
    for (var k = 0; k < n && L.conteggi(app3.stato(), dati).salvate < n; k++) {
      scrivi({risposta: "x"});
      $("salva").click();
    }
    ok("fine: tutte salvate e avviso di esportare", L.conteggi(app3.stato(), dati).salvate === n && !$("fine").hidden
       && $("messaggio").className === "ok");
    app3.ferma();

    if (!amb.immagini) { amb.fine(esiti); return; }
    // nel browser: ogni immagine si carica ed è mostrata alla dimensione naturale (nessun ridimensionamento)
    var img = $("figura"), caricate = 0, naturali = 0, problemi = [];
    function prova(j) {
      if (j >= n) {
        ok("immagini: " + caricate + " su " + n + " caricate", caricate === n, problemi.slice(0, 5).join("; "));
        ok("immagini: " + naturali + " su " + n + " alla dimensione naturale", naturali === n,
           "devicePixelRatio " + (root.devicePixelRatio || "?") + ", image-rendering " +
           (root.getComputedStyle ? root.getComputedStyle(img).imageRendering : "?"));
        amb.fine(esiti);
        return;
      }
      var v = dati.voci[j], fatto = false;
      function dopo(caricata) {
        if (fatto) return;
        fatto = true;
        if (caricata && img.naturalWidth > 0) {
          caricate += 1;
          var b = img.getBoundingClientRect();
          if (Math.abs(b.width - img.naturalWidth) < 0.5 && Math.abs(b.height - img.naturalHeight) < 0.5) naturali += 1;
          else problemi.push(v.id + " mostrata a " + b.width + "×" + b.height);
        } else {
          problemi.push(v.id + " non caricata");
        }
        prova(j + 1);
      }
      img.onload = function () { dopo(true); };
      img.onerror = function () { dopo(false); };
      setTimeout(function () { dopo(false); }, 10000);
      img.src = v.immagine;
    }
    prova(0);
  }

  root.RevisioneTest = {esegui: esegui};
})(typeof window !== "undefined" ? window : this);
