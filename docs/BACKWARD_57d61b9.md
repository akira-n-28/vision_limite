# Diagnosi tecnica a pesi fissi

L'indice 33672 vincola i cinque stati, i due prefissi e tutti i byte delle prove leggere.
Le forme effettive sono quelle dei tensori integrali firmati nei riferimenti 5 e 9.
Quattro coppie da due, lunghezze 698/338/355/762 in Diretto R2 e 173/122/442/435
in Memoria R0, rispettivamente 362/63/20/410 su 855 e 99/58/326/374 su 857.
Nessuno slicing dell'operazione sotto esame. Due lotti ordinari senza hook aggiunti,
due backward separati per coppia in ordine, somme FP32 delle prime repliche in ordine
di piano. Osservare prima di isolare tutte le coppie del blocco 24 o dei lettori 39 e 27.

Per sito isolare la prima coppia in ordine con Q,K,V, maschera, uscita e dY fissi
e almeno un gradiente in ingresso diverso. Tre grafi indipendenti e tre VJP sullo
stesso grafo. Se il backward concreto coincide con quello reale e lo scarto persiste
a dY imposto, provare il flag deterministico stretto fino al termine del backward.
Altrimenti fermare la decisione per quel percorso. Eventuale seconda alternativa
solo dopo revisione dell'errore, SDPA matematica circoscritta ai siti dimostrati.
Nessuna variazione di ambiente automatica. Tempi appaiati alternati, un riscaldamento
e quattro confronti per sito, undici VJP per sito e modo in tutto.

Uscita e dQ sulle query valide, dK e dV su tutte le chiavi raggiungibili da queste.
Verificare il bypass delle altre query e zeri strutturali di dY, dQ e gradienti KV
esclusi. Per ogni tensore, limite L2 uguale al massimo dei tre errori iniziali contro
la formula FP64 più la norma degli intervalli verso modulo crescente nel dtype effettivo.
I tre digest devono coincidere, così come le tre VJP sul grafo condiviso. Due lotti
interi in modalità candidata per ogni stato pertinente, stessi digest integrali
prima del clipping. Gli scarti fra politiche sono registrati separatamente.

La catena diagnostica usa al massimo 72 backward di coppie e 32 token imposti.
Zero aggiornamenti. Due processi di lettura sui due stati iniziali. A fine catena
serve riesaminare causa, forme, operatori, massimi locali, stabilità e accuratezza
prima di scrivere una politica per la calibrazione. Nessun permesso di training
è emesso dal launcher diagnostico.

## Seconda alternativa dopo il rifiuto del 33674

La traccia del blocco 24 identifica il backward cuDNN e tre dQ sullo stesso grafo.
Il flag stretto seleziona Flash nel caso isolato di Diretto. Sul lotto reale di R2
Torch rifiuta upsample_bilinear2d_aa_backward_out_cuda. La verifica locale matematica
riusa la prima coppia discriminante e le tre repliche iniziali del 33674, controllando
i digest dei tensori, dY, maschera e layout. Il flag stretto resta spento durante
questa seconda alternativa. Nessun altro intervento autorizzato.

Verificare il nodo cuDNN nelle attenzioni di identica famiglia e forma dei blocchi
0–24 di SigLIP2 e, per l'interazione in Memoria R2, nei lettori 3, 15, 27, 39.
Abilitare MATH solo dentro tali moduli, mai nelle autoattenzioni del decoder.
Verificare BMM, softmax, ripristino e otto attraversamenti per sito su due lotti
senza strumentazione di cattura. Tre VJP per grafi nuovi, tre sul grafo condiviso,
un riscaldamento e quattro tempi alternati contro il percorso storico. I criteri
numerici e gli elementi attivi sono quelli già fissati. La verifica in Memoria R0
dell'alternativa matematica serve per la composizione R2. La modalità stretta ha
precedenza in R0 e R1 se supera tutti i controlli.

Se rimane uno scarto sulla tabella posizionale dopo SDPA matematica, osservare
anche l'interpolazione antialias della prima coppia di R2 e imporre tre volte
lo stesso dY sull'operazione isolata. Usare come riscontro FP64 il prodotto per
le due matrici di pesi triangolari separabili con centri dei pixel, supporto
max(1, ingresso/uscita) e rinormalizzazione ai bordi. Per il gradiente usare
il prodotto per le trasposte. Esigere tre firme identiche per ripetibilità
e riportare errori assoluti e intervallo come diagnosi. Nessuna autorizzazione
a cambiare l'interpolazione né ad accettare uno scarto su tale parametro.
