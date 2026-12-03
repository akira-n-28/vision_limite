# Galleria del campione multimodale

Apri `index.html` con un doppio clic: funziona offline e non scarica nulla.

1. Scegli una scheda (grafici, formule, tabelle e pagine) o restano tutti i 180 esempi in ordine di ID.
2. Guarda l'immagine (un pixel dell'immagine per pixel CSS; «ingrandisci ×2» solo per comodità), leggi la domanda e
   scrivi la risposta, oppure segna «non so».
3. «Salva e mostra il gold» (o Invio) registra la prima risposta e mostra gold, esito secondo la regola, split, stile e
   per le formule la sorgente data a mathtext. Una modifica successiva si conta a parte e non sostituisce la prima.
4. Per segnalare un esempio spunta «ambiguo», «gold errato» o «illeggibile», aggiungi una nota se serve e premi
   «Salva segnalazione». Si può segnalare anche prima di rispondere.
5. Le due varianti di una coppia distano almeno 8 posizioni. Il confronto, con l'immagine dei pixel cambiati, si apre
   solo dopo aver risposto a entrambe.
6. Alla fine «Scarica JSON» (completo, reimportabile) o «Scarica TSV»; «Copia gli ID segnalati» mette negli appunti
   ID, segni e note.

Le regole di confronto sono quelle di `src/limite_vl/mm_correttore.py`; la galleria ne usa una copia in `logica.js`,
verificata sugli stessi casi (`dati/casi_correttore.js`). Per le formule vale la stessa scrittura: `x+x` e `2x` sono
risposte diverse, `x^2` e `x^{2}` uguali.
