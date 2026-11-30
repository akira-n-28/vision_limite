/* Esegue l'autotest con jsc dopo ambiente.js, i dati, logica.js, app.js e test.js. Stampa una riga per controllo e
 * l'esito finale. */
RevisioneTest.esegui({
  documento: document,
  immagini: false,
  tasto: function (el, key) { el.dispatchEvent(new KeyboardEvent("keydown", {key: key})); },
  fine: function (esiti) {
    var falliti = 0;
    esiti.forEach(function (e) {
      print((e.ok ? "ok   " : "FAIL ") + e.nome + (e.dettaglio ? "  (" + e.dettaglio + ")" : ""));
      if (!e.ok) falliti += 1;
    });
    print("ESITO JS: " + (esiti.length - falliti) + "/" + esiti.length);
  }
});
