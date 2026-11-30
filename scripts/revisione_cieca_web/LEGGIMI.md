# Revisione cieca · {N} immagini

Apri **`index.html`** con un doppio clic: si apre nel browser (Safari va bene, anche Chrome o Firefox). Non servono
server, installazioni o connessione.

Facoltativo, prima di iniziare: apri `verifica.html`. È un autotest nel tuo browser: prova salvataggio, modifiche,
esportazione e ripresa con una memoria finta e controlla che ogni immagine si carichi alla sua dimensione naturale. Deve
dire «Tutti i … controlli superati». Non tocca il tuo lavoro.

## Come si lavora

- Vedi un'immagine alla volta, con la sola domanda. L'ordine è casuale.
- L'immagine è alla sua risoluzione originale: un pixel dell'immagine per pixel della pagina, senza adattarla alla
  finestra e senza smussature (sugli schermi Retina ogni pixel occupa un blocco netto di pixel fisici). Lo zoom del
  browser (⌘+ e ⌘−) cambia questa scala: lascialo al 100% (⌘0).
- Scrivi la risposta come la daresti a voce, con quello che vedi.
- Segna **incerto** se rispondi ma non sei sicuro; **illeggibile** se dall'immagine non si può rispondere: in quel caso
  la risposta può restare vuota. Puoi aggiungere una **nota**, per esempio che cosa rende difficile la lettura.
- **Invio**, o «Salva e vai avanti», salva e passa alla prossima immagine senza risposta.
- Puoi tornare indietro e correggere: la prima risposta salvata resta registrata e ogni modifica viene contata.
- Il lavoro si salva da solo in questo browser a ogni salvataggio. Usa sempre lo stesso browser, oppure riprendi da un
  file esportato con «Riprendi da un file esportato».

## Alla fine

Premi «Esporta risultati (JSON)» e, se vuoi, «Esporta tabella (TSV)»: i file finiscono negli scaricamenti e sono quelli
da consegnare. Contengono solo gli ID delle immagini e le tue risposte.

## Che cosa c'è in questa cartella

- `index.html`: la revisione.
- `verifica.html` e `test.js`: l'autotest.
- `app.js`, `logica.js` e `stile.css`: la pagina.
- `dati/pacchetto.js`: per ogni immagine solo ID, file e domanda.
- `immagini/`: le {N} immagini, con l'ID come nome.

ID, nomi dei file e ordine sono casuali e non dicono nulla delle immagini. Le soluzioni non sono in questa cartella.

Pacchetto `{PACCHETTO}`, creato il {DATA}.
