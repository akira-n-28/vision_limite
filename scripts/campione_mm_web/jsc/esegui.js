/* Esegue l'autotest con jsc dopo ambiente.js, i dati, logica.js, app.js e test.js. */
CampioneTest.esegui({
  documento: document,
  fine: function (esiti) {
    var falliti = 0;
    esiti.forEach(function (e) {
      if (!e.ok) { print("FAIL " + e.nome + (e.dettaglio ? "  (" + e.dettaglio + ")" : "")); falliti += 1; }
    });
    print("ESITO JS: " + (esiti.length - falliti) + "/" + esiti.length);
  }
});
