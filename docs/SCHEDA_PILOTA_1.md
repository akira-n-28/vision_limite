# Scheda del primo pilota: coordinate e intersezioni visibili

**Stato:** proposta documentale del 2026-11-28, da approvare. Nessun job eseguito e nessun dato generato. Segue
l'indirizzo della tesi del 28 novembre in testa alla [pipeline](../PIPELINE_ADDESTRAMENTO_LIMITE_VL.md). Le fonti sono
`src/limite_vl/synth.py`, `src/limite_vl/synth_check.py`, [S2](specs/S2_AMMISSIONE_PRIME_FAMIGLIE.md) §§1-2.14 e §5 e
i rapporti dei job citati. I valori non ancora misurati sono indicati come tali.

## 1. Perimetro

È il primo esperimento di F1: un piccolo encoder a pesi casuali e un proiettore semplice, addestrati insieme, con
Violetto congelato. Il pilota usa solo sintetici propri, su tre compiti percettivi con risposta verificabile. Gli altri
compiti dei sintetici, MAVIS e UniMER restano fuori finché non si decide il mix.

| | `coord/quadrant` | `coord/coords` | `function/intersections` |
| --- | --- | --- | --- |
| Domanda | `In which quadrant is point L?` | `What are the coordinates of point L?` | `How many times do the graphs of f and g intersect in the figure?` |
| Risposta | `first`, `second`, `third`, `fourth` | `(x, y)`, interi | `0`, `1`, `2` |
| Scena | R ∈ {5, 6, 8}; da 2 a 5 punti etichettati, a distanza ≥ 2 dagli assi e fra loro | solo scene con tacche (60%); numeri a ogni unità (R ≤ 6) o ogni 2 (R = 8); da v4 la tacca −1 non ha numero | due grafici (metà delle scene function), R = 6. Rette: a ∈ {±0,5, ±1, ±2}, b ∈ {±1..±4}. Parabole: a ∈ {±0,25, ±0,5, ±1}, h ∈ {−3..3}, k ∈ {±1..±4}; \|f(0)\| ∈ [1, 5,5] |
| Tratto che conta | tutto il piano disegnato | la tacca sotto il punto | x ∈ [−7, 7] e \|y\| ≤ 7 (`visible_bound` = R + 1) |
| Domanda omessa | mai: i punti stanno a ≥ 2 dagli assi | senza tacche | intersezione a meno di 0,4 dal bordo del tratto, tangenza, radici a meno di 0,6, rette parallele, grafici a meno di 0,3 senza incrociarsi |
| QA ammesse in `synth-v4-candidato-3` (train / dev / test) | 49.880 / 2.605 / 253 | 29.946 / 1.630 / 134 | 6.086 / 327 / 26 |

Coord è uguale in v4 e v5. Per le intersezioni v5 cambia solo i nomi dei grafici nella domanda. Il punto di prova della
retta, quando la retta c'è, può finire su una coordinata dispari con R = 8: lì il numero manca e il valore si legge
contando le tacche.

## 2. Controlli del gold

| Controllo | `quadrant` | `coords` | `intersections` |
| --- | --- | --- | --- |
| Risposta del generatore | segni di x e y della specifica | coordinate della specifica | radici di f − g nel quadrato visibile (`_intersections`) |
| Verifica indipendente sul layout (`synth_check`) | segni dal marcatore disegnato, scarto minimo `SIDE` = 0,5 | valore alla tacca sotto il centro del marcatore: il numero centrato sulla tacca, oppure le tacche vicine numerate su una scala lineare (`axis_value`). Deve coincidere col punto | radici che cadono in un tratto disegnato di entrambi i grafici, con `EDGE` = 0,4, `CLOSE_ROOTS` = 0,6, `TANGENT` = 0,25 e il passo di campionamento (`visible_intersections`) |
| Secondo calcolo | — | — | cambi di segno sulle spezzate: coincide su 10.000 scene, 4.449 domande (job 30448) |
| Collaudi in `tests/test_synth.py` | `test_rendered_checks`: su 40 scene per famiglia nessuna risposta alterata risulta ok | `test_coords_from_ticks`, con positivi, negativi e risposta alterata; `test_origin_labels_v4` | `test_intersections`: `audit-68`, `synth-0049798`, casi costruiti, buchi del disegno |
| Esito sui dati v4 | tutte le QA ok sui 60.900 record degli shard, col digest del PNG nel layout (job 30448-30449) | idem. Sulle 20.000 scene in memoria del job 30418 le 58 coordinate senza numero si leggono dalle tacche | idem; in v3 il tipo era escluso per 37 target errati (S2 §2.1) |
| Revisione umana di `campione-2` (S2 §2.13) | fra 75 QA coord a caso, di tutti i tipi | 8 casi letti contando le tacche; una prima risposta (5, −5) per (−5, 5), poi corretta dal revisore | 75 QA function a caso e 26 casi mirati: 8 vicini al bordo, 8 grafici vicini, 10 della regola v4 |

Limiti (S2 §§2.6, 2.10, 2.13):
- **Checker.** Approva le risposte sul layout e non legge i pixel.
- **Intersezioni.** Prendono le formule dalla specifica, quindi l'indipendenza è parziale. Il conteggio sulle spezzate
  usa le stesse formule.
- **Revisione.** È di un solo revisore, su un campione, e non dà una stima: C8 non è applicato.
- **Stato.** Nessun record è `gold_verificato`. I tre tipi sono `ammessi` in candidato-3 e S2 è ancora una bozza.

Proposta per il checker del pilota: ricalcolare il segno di `quadrant` dal centro in pixel del marcatore rispetto
all'origine in pixel (`transform` del layout), invece che dai dati del marcatore.

## 3. Leggibilità

**Verificato, sul layout e alla risoluzione nativa:**
- immagini da 448 a 640 px per lato; il processor della baseline SigLIP2 lascia invariate tutte le 49 dimensioni
  (job 30449);
- testi dentro l'immagine e alti almeno 10 px, soglia ancora proposta. Il testo più basso del candidato misura 11,1 px
  (S2 §2.10);
- nessun testo sovrapposto a un altro testo o a un marcatore. Le 67 scene in quarantena per testi sovrapposti (65 coord,
  2 function) sono state riviste e riammesse. La regola vale per quelle 67, non per dati nuovi.

**Non verificato:**
- la lettura dei pixel;
- un grafico che attraversa un numero di tacca (job 30400) o il nome dell'altro grafico: per le sovrapposizioni il checker
  guarda solo testi e marcatori;
- le vicinanze ambigue senza sovrapposizione, come "R8" (S2 §2.5);
- l'immagine all'ingresso dell'encoder del pilota.

**Conseguenza.** La leggibilità va ricalcolata sull'immagine che vede il modello del pilota. Con la soglia di 10 px, i
testi più bassi tollerano una riduzione di al più il 10%. Se il pilota riduce le immagini, conviene ridisegnare le scene
alla dimensione d'ingresso e ripetere il checker: le invarianti in pixel valgono solo per il layout disegnato.
L'alternativa è tenere la risoluzione nativa. Da controllare alla risoluzione scelta:
- **`quadrant`:** marcatore, lettera e assi; associazione univoca fra lettera e punto;
- **`coords`:** tacche, che sporgono di 2,5-4,0 px per lato con R = 8 (S2 §2.5), numeri e allineamento del marcatore
  alla tacca. Il sottogruppo letto contando le tacche si riporta a parte;
- **`intersections`:** i due tratti, spessi 1,0-2,2 pt (1,4-3,1 px nativi) e tutti e due neri quando lo spessore è sotto
  1,5 pt. Gli incroci devono restare lontani dal bordo: 0,4 unità sono 12-17 px nativi.

## 4. Risorse grafiche e termini da verificare

Le risorse sono le stesse per i tre compiti e cambia solo che cosa si disegna:
- **disegno:** matplotlib, backend Agg, PNG scritto con Pillow, campioni dei grafici con numpy;
- **font:** DejaVu Sans o DejaVu Serif, scelti per nome (`_style`), dritti e corsivi o obliqui;
- **specifiche e semi:** libreria standard (`random`, `hashlib`);
- nessuna immagine esterna e nessun template.

Versioni nel lock dell'ambiente adottato (`env/uv.lock`): matplotlib 3.11.2, Pillow 12.3.0, numpy 2.3.5, fonttools
4.66.1. Dopo il ripristino vanno confermate con `outputs/env/freeze-29382.txt`.

| Compito | Elementi disegnati |
| --- | --- |
| `quadrant` | assi con frecce, marcatori `o`, lettere dei punti (dritte), `O`, `x` e `y` in corsivo; eventuali tacche, numeri e retta |
| `coords` | come `quadrant`, più tacche e numeri con il segno meno ASCII |
| `intersections` | assi ed eventuali tacche e numeri, due curve (nero e `#1f4e9c` da 1,5 pt), nomi dei grafici in corsivo |

Non è registrato quali file di font risolva matplotlib per "DejaVu Sans" e "DejaVu Serif". Possono essere le copie del
wheel (`mpl-data/fonts/ttf`) o quelle di sistema del nodo. La differenza conta per le licenze e per riottenere gli
stessi pixel nel nuovo account. Nel job di generazione vanno registrati percorso e sha256 dei quattro file usati (Sans,
Sans Oblique, Serif, Serif Italic), oppure i file vanno fissati nel generatore.

| Risorsa | Tesi (figure d'esempio) | Codice pubblicato | Pesi pubblicati |
| --- | --- | --- | --- |
| Font DejaVu (licenza derivata da Bitstream Vera e Arev; modifiche di DejaVu di pubblico dominio) | confermare sul testo distribuito che le condizioni riguardano copie e modifiche dei file di font e non le immagini prodotte. Con figure raster (PNG) nessun font si incorpora; con PDF o SVG si incorpora un sottoinsieme, e va conservato l'avviso | nessun file di font nel repository, da controllare | confermare che nessuna condizione si estende alle immagini di training o al modello |
| matplotlib e le librerie che incorpora nel wheel (per esempio FreeType e Agg) | licenza Matplotlib, di tipo PSF: da confermare l'assenza di condizioni sulle figure prodotte | il codice importa la libreria senza ridistribuirla; gli avvisi servono solo se si distribuiscono un ambiente o le wheel | nessuna condizione attesa, da confermare |
| Pillow (MIT-CMU) e numpy (BSD-3) | come matplotlib | come matplotlib | — |
| Codice del progetto (`synth.py`, `synth_check.py`, script) | — | nel repository non c'è un file di licenza: va scelta. I due moduli importano solo libreria standard, matplotlib, numpy e Pillow | — |
| Violetto, revisione `b1f3d572` | — | — | termini della scheda del modello nello snapshot, per ridistribuire pesi che lo contengono o lo richiedono, tokenizer compreso |

Le immagini e le risposte sono generate dal progetto, quindi non ci sono diritti di terzi su immagini o annotazioni. Il
corpus non si pubblica: bastano il generatore e le chiavi. Le figure della tesi conviene prenderle dallo stesso
generatore, in PNG.

## 5. Misura dell'uso dell'immagine

### 5.1 Scene riservate e di sviluppo

Gli insiemi esistenti non bastano:
- il test ha 253 QA `quadrant`, 134 `coords` e 26 `intersections`;
- le 300 coppie chiedono `side_x` e `side_y` (coord) e `opens` e `slope` (function), mai i tre compiti del pilota;
- test e coppie condividono 10 gruppi function;
- entrambi sono serviti alla valutazione storica di `scripts/f1c_eval.py`.

Proposta:
1. **Chiavi nuove** con un prefisso proprio, stessa versione del generatore e stessi stili del training. Elenco delle
   chiavi, specifiche e sha256 di PNG e QA si fissano in un manifest prima di ogni training del pilota.
2. **Istanza per compito,** più larga dello stato esatto di oggi:
   - coord: R e coordinate dei punti, senza lettere, tacche e stile;
   - intersezioni: coppia non ordinata di formule, senza nomi, etichette, tacche e stile.

   Una scena riservata o di sviluppo è esclusa se la sua istanza compare nel training o nell'altro insieme. Con un solo
   grafico gli stati function sono circa 600 (S2 §2.6), e due scene con le stesse formule e tacche diverse oggi non sono
   legate. Il tasso di collisione va misurato. Anche il dev di candidato-3 va ricontrollato con questa regola.
3. **Una QA per scena e compito,** così le unità sono indipendenti. Per `quadrant` e `coords` il punto si estrae col
   seme.
4. **Risposte bilanciate:**
   - `quadrant`: i quattro quadranti in parti uguali;
   - `intersections`: 0, 1 e 2 in parti uguali;
   - `coords`: strati per R e per sottogruppo, numero sulla tacca oppure conteggio delle tacche, con il secondo
     riportato a parte.
5. **Numerosità proposte:**
   - QA: 600 riservate e 300 di sviluppo per compito, con semiampiezza al 95% di circa 4 punti a un'accuratezza del 50%;
   - coppie: 300 riservate e 150 di sviluppo per compito, circa 5,7 punti.
6. **Uso:** le scelte si fanno sul dev. Il riservato si valuta una volta per ogni configurazione da riportare, e ogni
   valutazione si annota nel ledger.
7. **Facoltativo, stile non visto:** training con il solo DejaVu Sans e un riservato in DejaVu Serif. Il generatore
   alterna già le due famiglie.

### 5.2 Confronto solo testo

| Condizione | Che cosa misura | Quando |
| --- | --- | --- |
| T0, senza modello | prior delle etichette di training: classe più frequente, caso uniforme (25% `quadrant`, 33% `intersections`, quasi 0 `coords`), regola per lettera del punto come in S2 §2.14 | sui dati, prima del training |
| T1, senza immagine | stesso prompt senza immagine a Violetto congelato: indizi nel testo e prior del decoder | una volta, perché il decoder non cambia |
| T2, immagine neutra | immagine bianca della stessa dimensione attraverso encoder e proiettore addestrati: ciò che il canale visivo ha imparato senza contenuto | per ogni checkpoint valutato |

- **Guadagno visivo:** accuratezza con l'immagine meno la migliore di T0, T1 e T2, per compito e sugli stessi elementi.
  Il confronto con T2 è appaiato (McNemar esatto).
- **Formato.** Violetto non è addestrato al formato delle risposte, quindi T1 potrebbe sbagliare solo per il formato.
  Per questo si riporta anche la scelta forzata fra le opzioni dichiarate: `quadrant` e `intersections`, e come misura
  secondaria `coords` fra i 4 candidati del generatore.
- **Prompt di training.** Il loader attuale mette fino a 5 domande della stessa scena in un prompt. Prima di `quadrant`
  possono comparire `side_x`, `side_y` o `coords` sullo stesso punto, e le loro risposte nel target determinano il
  quadrante. È il caso già visto per `has_type` e `count_type` in S2 §2.14. Non è una scorciatoia in valutazione, che
  pone una domanda alla volta, ma riduce il segnale visivo nel training. Se ne misura la frequenza. Poi una domanda per
  esempio per i tre compiti, oppure nessuna domanda precedente sullo stesso punto.

### 5.3 Coppie con la stessa domanda e risposte diverse

Contratto, come `pair_contract` di `scripts/synth_candidate.py`:
- stessa domanda e stesse opzioni, risposte diverse, immagini diverse;
- un solo dettaglio cambiato;
- entrambe le varianti approvate dal checker;
- coppia nello stesso split.

| Compito | Variante b | Risposte | Bilanciamento |
| --- | --- | --- | --- |
| `quadrant` | il punto chiesto riflesso su un asse, come nelle coppie coord esistenti, senza la retta | il quadrante cambia sempre | quattro quadranti per due assi |
| `coords` | il punto chiesto spostato di un passo numerato lungo un asse; resta nello stesso quadrante, a ≥ 2 dagli assi e dagli altri punti | cambia una coordinata | x e y, verso + e − |
| `intersections` | un solo coefficiente di un solo grafico, per esempio il segno di a come nelle coppie function o il termine costante. Entrambe le varianti rispettano i margini; i nomi possono spostarsi | conteggi diversi | le sei transizioni fra 0, 1 e 2, per quanto si può |

**Misure:**
- **accuratezza di coppia:** coppie con entrambe le risposte giuste diviso coppie;
- **accuratezza per variante;**
- **quota di cambi:** coppie in cui la risposta del modello cambia.

Un modello che risponde senza guardare l'immagine, con decodifica deterministica, dà la stessa risposta alle due
varianti. Le risposte attese sono diverse, quindi la sua accuratezza di coppia è 0 per costruzione. Chi tira a caso in
modo uniforme ottiene 1/16 su `quadrant`, 1/9 su `intersections` e quasi 0 su `coords`. Si riportano intervalli esatti
per compito e per transizione. La soglia di riuscita si fissa con Davide prima dei risultati comparativi (pipeline
§15.2).

### 5.4 Correttore delle risposte

Va scritto per compito, versionato e collaudato con casi positivi e negativi prima di vedere gli esiti:
- **estrazione:** secondo il contratto di risposta (D3, ancora aperto), la risposta dopo l'eventuale prefill, prima riga,
  senza punteggiatura finale. Il prompt di valutazione è una domanda alla volta, col prefisso di una domanda
  (`f1c.QA_ONE`);
- **`quadrant`:** da `first` a `fourth`. Le equivalenze ammesse si fissano prima, per esempio `1st`, `I`,
  `quadrant I`. Più quadranti nella risposta valgono errore;
- **`coords`:** esattamente una coppia di interi con segno, con o senza parentesi e spazi, segno meno Unicode
  normalizzato, ordine (x, y);
- **`intersections`:** cifre da 0 a 2 o parole, con l'elenco fissato prima (`zero`, `one`, `two`, `once`, `twice`);
- **esiti:** `corretto`, `errato`, `non determinato` (formato non riconosciuto) ed errore tecnico. I non determinati
  contano come errori e si riportano a parte (pipeline §5.10.4).

## 6. Proprietà verificate e da collaudare

| Proprietà | Stato | Evidenza o intervento |
| --- | --- | --- |
| Risposta giusta sul layout, nei tre compiti | verificata | 60.900 record v4 (job 30448-30449), collaudi di S2 §5 |
| Conteggio delle intersezioni con un secondo calcolo | verificato | 4.449 domande su 10.000 scene (job 30448) |
| Corrispondenza fra layout e PNG, riproducibilità dalla chiave | verificata nell'ambiente adottato | job 30449; nel nuovo account va rifatta |
| Correttezza sui pixel | parziale | revisione di un campione, senza stima (S2 §2.13) |
| Leggibilità alla risoluzione nativa | verificata sul layout | invarianti del renderer; 67 scene riviste |
| Leggibilità all'ingresso dell'encoder del pilota | da collaudare | §3; dipende dalla risoluzione, da fissare |
| Assenza di scorciatoie testuali per i tre compiti | da misurare | S2 §2.14 copre solo le domande di presenza; T0 in §5.2 |
| Domande che si rivelano nello stesso prompt di training | da misurare | §5.2 |
| Distribuzione delle risposte per compito | da misurare | il report del candidato è fuori da git |
| Coppie dei tre compiti | da implementare | `synth.counterfactual` non le costruisce |
| Scene riservate e dev del pilota con istanze disgiunte | da generare | §5.1 |
| Correttore delle risposte per compito | da implementare e collaudare | §5.4 |
| File di font, versioni delle librerie, testi di licenza | da registrare e verificare | §4 |
| Licenza del codice del progetto | da decidere | nessun file di licenza nel repository |
| Termini di Violetto per i pesi | da verificare | scheda del modello nello snapshot `b1f3d572` |
| Stato S2 dei tre tipi | da decidere | `ammesso` in candidato-3, non `gold_verificato` |

## 7. Primo intervento necessario

Il primo intervento costruisce gli insiemi di misura del pilota. Sul Mac, con i collaudi, va scritto il codice che
produce:
- le coppie dei tre compiti, col loro contratto;
- le scene riservate e di sviluppo, con istanze disgiunte e una QA per scena;
- il correttore per compito.

Poi un job CPU genera questi insiemi, li passa al checker e al controllo del contratto, registra versioni e file di font
e misura senza modello la distribuzione delle risposte e le domande che si rivelano nei prompt. Il job richiede
l'ambiente ricostruito nel nuovo account; il codice e i suoi collaudi no.

Viene per primo per due motivi:
- senza questi insiemi il pilota misura l'accuratezza ma non l'uso dell'immagine;
- le scene riservate vanno fissate prima di qualsiasi training (pipeline §5.8.1).

Inoltre non dipende dall'encoder.

**Decisioni di Davide prima del run:**
1. risoluzione e token visivi dell'encoder, da cui dipende la leggibilità (§3);
2. contratto di risposta (D3) per training e valutazione;
3. numerosità degli insiemi e soglie di riuscita;
4. corpus: shard v4 ripristinati con candidato-3, già rivisto, oppure rigenerato nel nuovo account con l'ambiente
   registrato. In entrambi i casi le scene riservate sono nuove;
5. versione del generatore (v4 o v5) e mix: solo i tre compiti o anche gli altri compiti ammessi.

Restano fuori da questa scheda la costruzione dell'encoder da configurazione e seme, la verifica dei gradienti, il
salvataggio e il ricaricamento (pipeline, «Prima del run»), oltre alla ricostruzione dell'ambiente dopo il ripristino.
