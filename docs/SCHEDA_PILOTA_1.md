# Scheda del primo pilota: tre encoder preaddestrati su coordinate e intersezioni visibili

**Stato:** aggiornata il 2026-12-06. I tre addestramenti comparativi sono conclusi (job 31912-31914), con la prima
tabella sullo sviluppo (job 31915, §10) secondo il protocollo registrato prima dei run (§8, commit `bef56cb`). Davide
ha scelto SigLIP2 SO400M NaFlex come encoder di Limite-VL. L'esperimento di sola inferenza sulle coordinate (§10.3),
registrato prima dell'inferenza, è concluso (job 31928-31931): aiuta solo l'anello attorno al punto nominato, di poco.
Il primo run F1 del proiettore (§11) è concluso (job 31949, punteggio 31950): sullo sviluppo v4 impara conteggi,
forme, grafici e numeri scritti, ma non lega le lettere alle posizioni, e sullo sviluppo del pilota resta sotto il 31912
(§11.8). La
continuazione F1 (§12) è conclusa: NorMuon nel trainer, verificato contro l'Algoritmo 1 del report di Violetto, coppie con
le lettere scambiate e mix da 8.000 esposizioni (job 31978), collaudo H100 (job 31979), due run da 500 passi (job
31980-31981) e punteggio corretto (job 31983). Si resta su AdamW: NorMuon guadagna +1,6 punti di coppie [−1,1; +4,3],
sotto il margine; entrambi migliorano il pilota di 18-19 punti sul passo 3080 senza perdere lo sviluppo v4, e nessuno
impara le lettere (§12.7). Il riservato resta chiuso. Dopo §12:
- confronto F1 da zero (§§13-14);
- confronto fra livelli di SigLIP2 (§15), vinto dal blocco 24;
- campione e mix F1 multimodale (§§16-17);
- sei architetture (§18) con la LayerNorm per patch appresa (§19): collaudi GPU 32110 e 32113 conformi, sei config pronte
  per i run completi, che partono col via libera di Davide;
- diagnosi di sola inferenza dei rami al passo 12 (§20): i rami reiniettati di C ed F non arrivano alle predizioni, e
  Claude propone un collaudo mirato della scala prima dei loro run completi;
- reiniezione riscalata in C e F (§21, incarico di Davide del 2026-12-04): protocollo e regola registrati prima dei
  job (`f72bbec`); test 32144, collaudo GPU 32145 e diagnosi 32146 conformi. Per la regola registrata la reiniezione
  riscalata è raccomandata sia per C sia per F (§21.6).
- sei training completi A-F (§22, incarico di Davide del 2026-12-05): criterio, digest delle config, punteggio e metodo
  della latenza registrati prima del primo lancio. Job 32162-32171 conformi; per la regola registrata la scelta è F
  (primario 59,50), con C finalista vicina (59,08, esclusa per 1,84 punti di margine nelle pagine) e più veloce
  (§22.10).
- norm dei rami DeepStack dopo il 2×2 in C e F (§23, incarico di Davide del 2026-12-05): job 32191-32224 conformi; per
  la regola registrata fra le due nuove la scelta è C3 (primario 60,06, unica ammessa; F3 esclusa per la geometria,
  −6,89 punti), più veloce di 2,85 ms. Rispetto ai riferimenti storici C +0,98 e F −1,08 punti di primario, IC95 con lo
  zero (§23.9).
- encoder SigLIP2 in BF16 sul checkpoint C3, sola inferenza (§24, incarico di Davide del 2026-12-05): feature in float32
  al confine fra encoder e proiettori; condizioni, controlli, misure e lettura registrati prima delle uscite BF16. Job
  32236-32240 conformi; per la lettura registrata BF16: TTFT −26,40 ms (da 70,29 a 43,90), picco allocato −0,86 GiB,
  primario +0,27 punti [−0,31; +0,84], pagine +1,65 unico IC95 lontano dallo zero (§24.7).
- efficienza di C3 a parità di architettura, pesi e dati (§25, incarico di Davide del 2026-12-06): matrici dei
  proiettori in bf16 in inferenza, loss sulle sole posizioni supervisionate nel training F1, throughput delle
  valutazioni a batch 1, 2, 4 e 8; protocollo, campioni, tolleranze e letture registrati prima dei job.

Storia: ingressi dei tre encoder (job 31876), passo tecnico (31878), insiemi e correttore
(31880), verifiche CPU (31895-31906), revisione cieca delle intersezioni (§7.1.6), collaudo GPU (31905, 31907), T0, T1 e
verifica di `predici` (31910, 31911).

**Che cosa misura il pilota.** La generalizzazione a geometrie nuove dello stesso generatore: stessi stili e famiglie di
scene, istanze geometriche disgiunte fra gli insiemi. Prima di scegliere l'encoder per tutto Limite-VL servirà una
conferma su grafici prodotti indipendentemente; è un passaggio futuro, fuori da questo pilota.

**Che cosa si riusa:**
- il generatore sintetico v4;
- i verificatori geometrici (`synth_check.py`, `pilota1.py`);
- la preparazione dei batch (`processing.py`, `collator.py`);
- i checkpoint di Violetto e SigLIP2;
- la struttura del proiettore 2×2 + MLP.

I pesi dei precedenti adapter F1/F2 restano fuori dal pilota. È escluso anche `function/exists`, per la scorciatoia
sui nomi `f`/`g` (`docs/inventari/synth-v4-scorciatoia-exists-lotto-1.json`).

Questa versione aggiorna quella del 2026-11-28 (`9888c9e`, branch `claude/pilota-1`), che prevedeva un piccolo encoder
a pesi casuali. Le fonti sono `src/limite_vl/synth.py`,
`synth_check.py` e `pilota1.py`, [S2](specs/S2_AMMISSIONE_PRIME_FAMIGLIE.md), l'insieme di sviluppo del job 31850, la
revisione cieca di Davide del 2026-11-30 e la verifica su CPU degli ingressi del job 31876. I valori non ancora misurati
sono indicati come tali.

**Decisione di Davide del 2026-11-30.** Il primo pilota confronta tre encoder preaddestrati con lo stesso Violetto e rinvia
l'encoder da zero. La decisione supera le indicazioni precedenti sull'encoder da zero e sul confronto col ViT di Qwen,
compresa la riga «F1 · Apprendimento visivo da zero» dell'indirizzo della tesi del 28 novembre. Quell'indirizzo sta in
testa alla pipeline sul branch `claude/pilota-1` (`e512796`) e va allineato quando si uniscono i branch. Tesi, codice e
pesi sono destinati alla pubblicazione. La scelta dei tre candidati autorizza il confronto sperimentale, mentre i pesi da
pubblicare si scelgono dopo (§2.2).

**Decisione di Davide del 2026-12-01: SigLIP2 SO400M NaFlex** (`google/siglip2-so400m-patch16-naflex`, snapshot
`cc24074f`) è l'encoder di Limite-VL, sulla base della tabella del §10.1. Kanana-2 Medium e Tiny escono dagli esperimenti
successivi; i loro run 31913 e 31914 restano come confronto. Il §1 e il §10.2 (punto 4) chiedevano una conferma su grafici
prodotti indipendentemente prima di scegliere l'encoder: resta da stabilire con Davide se mantenerla come verifica
successiva. Il passo seguente è capire perché il modello sbaglia le coordinate (§10.3).

## 1. Perimetro

È il primo esperimento di F1, con lo stesso Violetto (`b1f3d572`) congelato e tre encoder preaddestrati e congelati, ciascuno
con un proiettore nuovo (§8). Il pilota usa solo sintetici propri, su tre compiti percettivi con risposta aperta
verificabile. Gli altri compiti dei sintetici, MAVIS e UniMER restano fuori finché non si decide il mix.

| | `coord/quadrant` | `coord/coords` | `function/intersections` |
| --- | --- | --- | --- |
| Domanda | `In which quadrant is point L?` | `What are the coordinates of point L?` | `How many times do the graphs of f and g intersect in the figure?` |
| Risposta aperta | `first`, `second`, `third`, `fourth` | `(x, y)`, interi | `0`, `1`, `2` |
| Scena | R ∈ {5, 6, 8}; da 2 a 5 punti etichettati, a distanza ≥ 2 dagli assi e fra loro | solo scene con tacche (60%); numeri a ogni unità (R ≤ 6) o ogni 2 (R = 8); da v4 la tacca −1 non ha numero | due grafici (metà delle scene function), R = 6. Rette: a ∈ {±0,5, ±1, ±2}, b ∈ {±1..±4}. Parabole: a ∈ {±0,25, ±0,5, ±1}, h ∈ {−3..3}, k ∈ {±1..±4}; \|f(0)\| ∈ [1, 5,5] |
| Tratto che conta | tutto il piano disegnato | la tacca sotto il punto | x ∈ [−7, 7] e \|y\| ≤ 7 (`visible_bound` = R + 1) |
| Domanda omessa | mai: i punti stanno a ≥ 2 dagli assi | senza tacche | intersezione a meno di 0,4 dal bordo del tratto, tangenza, radici a meno di 0,6, rette parallele, grafici a meno di 0,3 senza incrociarsi |
| QA ammesse in `synth-v4-candidato-3` (train / dev / test) | 49.880 / 2.605 / 253 | 29.946 / 1.630 / 134 | 6.086 / 327 / 26 |

Coord è uguale in v4 e v5. Per le intersezioni v5 cambia solo i nomi dei grafici nella domanda. Il punto di prova della
retta, quando la retta c'è, può finire su una coordinata dispari con R = 8: lì il numero manca e il valore si legge
contando le tacche. Negli insiemi del pilota questo riguarda solo 4 scene di addestramento: nessun esempio di sviluppo o
di test richiede di contare tacche senza numero per ricavare una coordinata (§7.1.4).

## 2. Encoder, codice e licenze

### 2.1 I tre encoder

| | SigLIP2 so400m NaFlex | Kanana-2 medium | Kanana-2 tiny |
| --- | --- | --- | --- |
| Ruolo | riferimento, già integrato nel codice | confronto a dimensione simile | confronto per efficienza |
| Repository e revisione | `google/siglip2-so400m-patch16-naflex` `cc24074f` | `kakaocorp/kanana-2-vision-encoder-medium` `f97bf1d1` | `kakaocorp/kanana-2-vision-encoder-tiny` `df5f3b77` |
| Parametri della torre visiva | 412,6 M, senza testa | 426,9 M | 98,7 M |
| Larghezza delle feature, strati | 1152, 27 | 768, 28 | 512, 18 |
| Patch | 16 px | 16 px, l'immagine ripetuta su 2 fotogrammi | come medium |
| Posizioni, attenzione | apprese su 16×16 e interpolate; attenzione piena | apprese su 48×48 e interpolate, RoPE 2D; strati ad attenzione piena e a finestra di 1024 token | come medium |
| Ordine delle patch in ingresso e in uscita | riga per riga | per blocchi 2×2 | per blocchi 2×2 |
| Norm finale nell'encoder | sì (`post_layernorm`) | no: secondo il codice la applica il merger a valle | no |
| Ingresso del proiettore dopo il 2×2 | 4608 | 3072 | 2048 |
| Codice | transformers 5.6.2 | file dello snapshot importati solo con gli SHA-256 fissati (`kanana_code`), senza `trust_remote_code` | gli stessi file di medium |
| Nel progetto | configurazione e pesi dal 2026-10-07 | codice, configurazioni, LICENSE e README (gruppo `pilota1-encoder`); pesi da scaricare, 0,85 GB | come medium; pesi 0,20 GB |
| Licenza | Apache-2.0 | Kanana Open License Agreement | la stessa |

Il codice di Kanana-2 funziona con l'ambiente adottato, `venvs/build-31843` con transformers 5.6.2: costruzione dalla
configurazione e forward su CPU nel job 31876. Le chiavi dei pesi, lette dall'intestazione di `model.safetensors`,
coincidono coi nomi dei moduli: 339 tensori bf16 per medium e 219 per tiny, senza norm finale.

### 2.2 Licenza di Kanana

I due repository hanno lo stesso `LICENSE` (Kanana Open License Agreement, sha256 `80745468…`). Ne riporto le condizioni
pertinenti, senza trarne una conclusione giuridica.
- **Uso e modifiche** (§2.1-2.2): licenza non esclusiva e gratuita per usare, riprodurre, distribuire, creare derivati e
  modificare. L'uso deve rispettare le leggi e le Guidelines For Responsible AI di Kakao, che l'accordo incorpora. Le
  Guidelines non stanno nello snapshot e vanno lette prima di pubblicare.
- **Ridistribuzione** (§3.1(i)-(iv)): chi distribuisce Kanana o un derivato deve riportare l'obbligo di §2.2 negli accordi
  d'uso, consegnare una copia dell'accordo e segnare i file modificati. Deve anche aggiungere un file «Notice» con il
  testo «Kanana is licensed in accordance with the Kanana Open License Agreement. Copyright © KAKAO Corp. All Rights
  Reserved.».
- **Nome del modello distribuito** (§3.1(v)): «Powered by Kanana» va mostrato in modo riconoscibile nella documentazione e
  nelle pagine collegate. Chi usa materiali Kanana o i loro output per creare, addestrare, migliorare o potenziare altri
  modelli e li distribuisce deve mettere «Kanana» come prefisso del nome di quei modelli. La clausola vale per i pesi
  pubblicati che derivano da un encoder Kanana o dalle sue feature, non per quelli col solo SigLIP2.
- **Usi commerciali** (§4): servono licenze separate per offrire l'accesso via API o cloud, per le integrazioni o le
  installazioni presso terzi e per l'uso su dispositivo.
- **Pesi** (§9.4): non si estraggono, copiano, distribuiscono o modificano, né si usano per addestrare nuovi modelli, se
  non nei modi previsti dall'accordo.
- **Legge e foro** (§11): diritto coreano, arbitrato a Seoul.

Nel repository non entra nessun file di Kanana: il codice resta nella cache HF e `kanana_code` lo verifica. La scelta dei
pesi da pubblicare, e quindi del loro nome, segue il confronto.

## 3. Controlli del gold

| Controllo | `quadrant` | `coords` | `intersections` |
| --- | --- | --- | --- |
| Risposta del generatore | segni di x e y della specifica | coordinate della specifica | radici di f − g nel quadrato visibile (`_intersections`) |
| Verifica indipendente sul layout (`synth_check`) | segni dal marcatore disegnato, scarto minimo `SIDE` = 0,5 | valore alla tacca sotto il centro del marcatore: il numero centrato sulla tacca, oppure le tacche vicine numerate su una scala lineare (`axis_value`). Deve coincidere col punto | radici che cadono in un tratto disegnato di entrambi i grafici, con `EDGE` = 0,4, `CLOSE_ROOTS` = 0,6, `TANGENT` = 0,25 e il passo di campionamento (`visible_intersections`) |
| Secondo calcolo | centro in pixel del marcatore rispetto all'origine in pixel (`pilota1.quadrant_from_pixels`) | tacche e numeri disegnati sotto il centro in pixel del marcatore | incroci delle spezzate disegnate da matplotlib; coincide su 10.000 scene, 4.449 domande (job 30448) |
| Collaudi in `tests/test_synth.py` e `tests/test_pilota1.py` | `test_rendered_checks`: su 40 scene per famiglia nessuna risposta alterata risulta ok; quadrante dai pixel su un layout costruito | `test_coords_from_ticks`, con positivi, negativi e risposta alterata; `test_origin_labels_v4` | `test_intersections`: `audit-68`, `synth-0049798`, casi costruiti, buchi del disegno; spezzate costruite |
| Esito sui dati v4 | tutte le QA ok sui 60.900 record degli shard, col digest del PNG nel layout (job 30448-30449) | idem. Sulle 20.000 scene in memoria del job 30418 le 58 coordinate senza numero si leggono dalle tacche | idem; in v3 il tipo era escluso per 37 target errati (S2 §2.1) |
| Insieme di sviluppo (job 31850, 10 coppie per compito) | checker e secondo calcolo 20/20 | 20/20, tutte lette dal numero sulla tacca | 20/20 |
| Revisione cieca di Davide sui 60 PNG nativi | 19/20 alla consegna, 20/20 dopo il riesame | 18/20, poi 20/20 | 18/20, poi 20/20 |

Nella consegna cieca i disaccordi sono stati cinque: un quadrante dato con le coordinate del punto, due coordinate in
ordine inverso, un conteggio che includeva un incrocio fuori dal tratto disegnato e uno che mancava l'incrocio vicino al
vertice di una parabola. Il riesame ha confermato i gold. Prima del confronto fra modelli vanno fissati due criteri: l'ordine `(x, y)` e,
per le intersezioni, il conteggio sul solo tratto disegnato (§7.4).

Limiti (S2 §§2.6, 2.10, 2.13):
- **Checker.** Approva le risposte sul layout e non legge i pixel.
- **Intersezioni.** Prendono le formule dalla specifica, quindi l'indipendenza è parziale. Il conteggio sulle spezzate
  usa le stesse formule.
- **Revisione.** È di un solo revisore, su 60 scene di sviluppo, e non dà una stima: C8 non è applicato.
- **Stato.** Nessun record è `gold_verificato`. I tre tipi sono `ammessi` in candidato-3 e S2 è ancora una bozza.

## 4. Ingressi dei tre encoder e leggibilità (job 31876)

### 4.1 Politiche e processori

Le due politiche valgono per tutti e tre gli encoder.
- **Nativa:** l'immagine com'è. Le 60 scene hanno lati multipli di 32, da 448 a 640 px, e il budget di patch è quello
  esatto dell'immagine.
- **448:** il lato lungo passa a 448 px con le proporzioni, col bicubico di Pillow e senza mai ingrandire. Poi si
  aggiunge bianco a destra e in basso fino al multiplo di 32 successivo, al più 30 px. La figura resta intera.

Il percorso del progetto è `processing.image_to_patches` con l'ordine dell'encoder e, per Kanana, `modeling.kanana_patches`.
- **Nessun ridimensionamento né padding dei processori**, con entrambe le politiche e per tutti e tre gli encoder. I pixel
  ricostruiti dalle patch sono quelli dell'immagine data al processore in 120 casi su 120, e le griglie coincidono.
- **Processori ufficiali.** Il percorso del progetto coincide entro 5,9·10⁻⁸ sui valori normalizzati con
  `Siglip2ImageProcessor`, con `max_num_patches` uguale alle patch dell'immagine, e con `Kanana2VisionEncoderImageProcessor`.
- **Tiny e medium ricevono ingressi identici.** Hanno gli stessi `preprocessor_config.json` e `image_processing_kanana2_ve.py`,
  e il processore non legge `config.json`. I tensori dei due processori sono identici su 120 immagini su 120, quindi la
  colonna «Kanana-2» vale per entrambi.
- **Configurazione fissata di SigLIP2.** Con il `max_num_patches` 256 del suo `preprocessor_config.json` il processore
  ufficiale ridurrebbe le scene native a 56-64 token. Il progetto passa sempre il budget esatto.
- **Perché il bianco a 448.** Con le dimensioni proporzionali senza bianco, il processore di Kanana ridimensionerebbe di
  nuovo 50 immagini su 60 al multiplo di 32 più vicino, deformandole fino al 4,1%. Il percorso SigLIP2 le porterebbe
  invece al multiplo superiore, e gli encoder vedrebbero pixel diversi.

### 4.2 Griglie e token

| | Nativa | 448 |
| --- | --- | --- |
| Dimensioni date ai processori | come l'originale, 448-640 px per lato | da 352×448 a 448×448; lato corto scalato 330-448 px, scala 0,70-1 |
| Bianco aggiunto | nessuno | in 50 immagini su 60, fino a 30 px; 4,2% dell'area in media |
| Griglia di patch | da 28 a 40 per lato | da 22 a 28 per lato |
| Patch nell'encoder | 784-1600; 42 immagini su 60 oltre 1024 | 616-784 |
| Token visivi dopo il 2×2 | 196-400, media 286,1 | 154-196, media 180,6 |
| Media per compito: quadrant, coords, intersections | 301,8; 266,4; 290,0 | 182,0; 179,2; 180,6 |
| Totale sulle 60 scene | 17.164 | 10.836, cioè 0,631 della nativa |

Per ogni immagine dimensioni, passi, griglia e token sono in `ingressi.tsv` del job 31876. Le due varianti di ogni coppia
hanno la stessa dimensione e quindi gli stessi token.

### 4.3 Leggibilità sui pixel trasformati

I ritagli sono i pixel ricostruiti dalle patch che riceve l'encoder, affiancati a scala 1:1. Le misure vengono dal layout
ridisegnato, che ha gli stessi pixel dei PNG del job 31850.

| Caso | Nativa | 448 |
| --- | --- | --- |
| Coordinate negative, `coords-01-b`, G(−4, −6), scala 0,82 | numeri alti 12,5 px, meno netto | 10,3 px, meno ancora leggibile ma più sottile e chiaro |
| Associazione fra punto e lettera, `quadrant-02-b`, dove la lettera chiesta è più vicina a un altro elemento | R a 12,0 px dal suo punto, l'elemento più vicino a 23,4 px | 9,9 e 19,3 px: la geometria relativa non cambia e l'associazione resta univoca |
| Tacche piccole, `coords-08-a`, E(−8, 6), R = 8, scala 0,74 | tacca lunga 5,6 px in tutto, «−8» alto 12,5 px | tacca di 4,1 px, circa 2 per lato; «−8» di 9,2 px col meno grigio chiaro, letto a fatica |
| Quasi contatto, `intersections-08-b`, risposta 0, scala 0,82 | centri dei tratti a 5,3 px, bianco pieno fra i due | centri a 4,4 px; il bianco resta, contrasto 0,98 contro 1,00 |
| Incrocio a 12,5°, `intersections-03-b`, scala 0,70 | i due tratti sembrano uno solo per 26 px | per 31 px, misurati in pixel nativi; l'incrocio si vede ancora perché le curve hanno colori diversi; i numeri delle tacche, come −4, −5 e −6 accanto, scendono da 12,4 a 8,7 px |

Su tutte le scene, a 448:
- il testo più basso scende da 11,1 a 8,2 px, e 10 immagini su 60 vanno sotto la soglia proposta di 10 px: 4 quadrant,
  4 coords e 2 intersections;
- in coords le tacche più corte scendono da 5,6 a 4,1 px, e 4 immagini su 20 hanno tacche sotto 5 px;
- le distanze fra lettere e punti scalano tutte insieme. La lettera dista dal suo punto al più 12,0 px nativi, 9,9 a 448;
  dal punto o dalla lettera più vicini almeno 23,4 px, 19,3 a 448.

Le 77 sovrapposizioni delle 67 scene riammesse restano casi giudicati leggibili alla risoluzione nativa. Sono 73 fra la
lettera di un punto e il numero di una tacca, 2 fra la `O` dell'origine e una lettera e 2 fra il nome `g` e la tacca −3
(S2). A 448 non sono state riesaminate.

Limite: nei due casi di intersezione le curve hanno colori diversi. In 5 coppie su 10 dell'insieme di sviluppo le due
curve sono entrambe nere, e lì quasi contatti e incroci stretti a 448 non sono stati misurati.

### 4.4 Raccomandazione: risoluzione nativa

La nativa conserva le invarianti verificate sul layout, cioè testo ≥ 11,1 px, tacche ≥ 5,6 px e segni meno pieni. Sono le
stesse immagini lette da Davide nella revisione cieca. A 448 si perdono proprio i dettagli da cui dipende `coords`, il meno
dei numeri negativi e le tacche di R = 8, mentre quadranti e intersezioni restano leggibili. Il costo è di 286 token in
media per immagine contro 181, cioè 1,58 volte, con un massimo di 400 sotto il tetto di 768 del processore. Immagine,
domanda e risposta stanno nella finestra locale di 1024 token di Violetto.

Va tenuto presente che alla nativa SigLIP2 riceve più di 1024 patch in 42 immagini su 60. È oltre la lunghezza delle
sequenze del suo addestramento NaFlex (articolo di SigLIP 2), mentre Kanana-2 è previsto fino a 1.638.400 pixel. Le
accuratezze si riportano quindi anche separate per immagini fino a 1024 patch e oltre. Se Davide preferisce restare entro
1024 patch per tutti, serve un terzo punto da misurare, per esempio un lato lungo di 512 px, non provato qui.

## 5. Ordine delle patch fino al proiettore (job 31876)

SigLIP2 riceve e restituisce le patch riga per riga, Kanana-2 per blocchi 2×2, come il suo processore e le sue tabelle di
posizione. Il proiettore del progetto raggruppava sempre come se le patch arrivassero per righe. Con le feature di Kanana
avrebbe formato token con patch lontane, lasciando giuste tutte le forme dei tensori. La modifica è minima e comune ai due
Kanana (commit `3b52d7f`):
- `PATCH_ORDER` per tipo di encoder;
- `image_to_patches` e `LimiteVLProcessor` con l'ordine dell'encoder;
- `PixelShuffleProjector`, che per l'ordine «blocks» concatena 4 patch consecutive senza riordinarle;
- `load_kanana_vision` e `kanana_patches` per il formato d'ingresso di Kanana.

Verifiche, tutte superate:
- **Patch numerate.** Su griglie 22×30, 20×28 e 12×20, con tre immagini nello stesso batch e 1 o 3 gruppi di lunghezza, i
  365 token che escono da `encode_images` portano i 4 numeri attesi dal blocco 2×2, riga per riga, in entrambi gli ordini.
- **Tabelle di posizione.** Le coordinate RoPE di Kanana (`image_position_tables`) coincidono con quelle delle patch del
  processore, e le posizioni ridimensionate di SigLIP2 seguono la griglia riga per riga.
- **Perturbazione di 8 patch** con i tre encoder veri a pesi casuali. Cambia di più la posizione della patch nell'encoder
  e, dopo il proiettore, il token del suo blocco. Il rapporto fra il primo e il secondo token è almeno 3,1 per SigLIP2,
  10,7 per medium e 6,3 per tiny.
- **Ricostruzione** di `intersections-03-b` dai token del proiettore: identica per SigLIP2 e per Kanana.
- **Controlli negativi.** Con l'ordine sbagliato tutti i 365 token sono errati, e nello stesso token finiscono patch
  distanti fino a 29 posizioni della griglia (feature di SigLIP2) o 17 (feature di Kanana). La perturbazione finisce nel token sbagliato previsto in 6 prove informative su 6, e la scena
  ricostruita è rimescolata con le stesse forme dei tensori.

## 6. Risorse grafiche e termini

Le risorse sono le stesse per i tre compiti e cambia solo che cosa si disegna:
- **disegno:** matplotlib, backend Agg, PNG scritto con Pillow, campioni dei grafici con numpy;
- **font:** DejaVu Sans o DejaVu Serif, scelti per nome (`_style`), dritti e corsivi o obliqui;
- **specifiche e semi:** libreria standard (`random`, `hashlib`);
- nessuna immagine esterna e nessun template.

| Compito | Elementi disegnati |
| --- | --- |
| `quadrant` | assi con frecce, marcatori `o`, lettere dei punti (dritte), `O`, `x` e `y` in corsivo; eventuali tacche, numeri e retta |
| `coords` | come `quadrant`, più tacche e numeri con il segno meno ASCII |
| `intersections` | assi ed eventuali tacche e numeri, due curve (nero e `#1f4e9c` da 1,5 pt), nomi dei grafici in corsivo |

**Condizioni effettive (job 31850).** Il backend Agg ha caricato i quattro file DejaVu del wheel di matplotlib di
`venvs/build-31843` (`mpl-data/fonts/ttf`), non le copie di sistema del nodo: `DejaVuSans.ttf` (`3fdf69ca…`),
`DejaVuSans-Oblique.ttf` (`ccdf74b3…`), `DejaVuSerif.ttf` (`10724495…`) e `DejaVuSerif-Italic.ttf` (`3e7994fb…`). Accanto
ai font c'è la licenza `LICENSE_DEJAVU` (`d75938de…`); è registrata anche quella di matplotlib (`822e8e52…`). L'ambiente è
Python 3.12.3, matplotlib 3.11.2, numpy 2.3.5, Pillow 12.3.0, fonttools 4.66.1 e FreeType 2.14.3. Nel job 31876 le 60 scene
si ridisegnano dalla specifica con gli stessi byte.

| Risorsa | Tesi (figure d'esempio) | Codice pubblicato | Pesi pubblicati |
| --- | --- | --- | --- |
| Font DejaVu (licenza derivata da Bitstream Vera e Arev; modifiche di DejaVu di pubblico dominio) | confermare sul testo distribuito che le condizioni riguardano copie e modifiche dei file di font e non le immagini prodotte. Con figure raster (PNG) nessun font si incorpora; con PDF o SVG si incorpora un sottoinsieme, e va conservato l'avviso | nessun file di font nel repository, da controllare | confermare che nessuna condizione si estende alle immagini di training o al modello |
| matplotlib e le librerie che incorpora nel wheel (per esempio FreeType e Agg) | licenza Matplotlib, di tipo PSF: da confermare l'assenza di condizioni sulle figure prodotte | il codice importa la libreria senza ridistribuirla; gli avvisi servono solo se si distribuiscono un ambiente o le wheel | nessuna condizione attesa, da confermare |
| Pillow (MIT-CMU) e numpy (BSD-3) | come matplotlib | come matplotlib | — |
| SigLIP2 so400m (Apache-2.0) | citare | il codice lo carica con transformers, senza ridistribuirlo | se i pesi lo contengono: testo della licenza e attribuzione |
| Kanana-2 medium e tiny (Kanana Open License) | citare; Kakao non rivendica diritti sugli output (§5) | nessun file di Kanana nel repository; il codice li verifica nella cache HF | le condizioni di §2.2, compreso il prefisso «Kanana» nel nome |
| Codice del progetto (`synth.py`, `synth_check.py`, `pilota1.py`, script) | — | nel repository non c'è un file di licenza: va scelta | — |
| Violetto, revisione `b1f3d572` | — | — | termini della scheda del modello nello snapshot, per ridistribuire pesi che lo contengono o lo richiedono, tokenizer compreso |

Le immagini e le risposte sono generate dal progetto, quindi non ci sono diritti di terzi su immagini o annotazioni. Il
corpus non si pubblica: bastano il generatore e le chiavi. Le figure della tesi conviene prenderle dallo stesso
generatore, in PNG.

## 7. Misura dell'uso dell'immagine

### 7.1 Insiemi (job 31880)

Gli insiemi del confronto sono in `data/pilota-1/insiemi-1/` (manifest `f3d9ab73…`; rapporto in
`rapporti/pilota1-insiemi-31880/` sul Mac). Li ha generati `scripts/pilota1_insiemi.py` col generatore v4, solo per i tre
compiti (`function/exists` escluso):

| Insieme | Prefisso delle chiavi | Coppie per compito | Scene in tutto | Uso |
| --- | --- | --- | --- | --- |
| addestramento | `pilota1-addestramento-` | 600 | 3600 | i tre addestramenti |
| sviluppo | `pilota1-sviluppo2-` | 150 | 900 | le scelte; ingressi con ID opachi in `valutazione/sviluppo/` |
| riservato | `pilota1-riservato-` | 300 | 1800 | una valutazione per configurazione, annotata nel ledger; ID opachi in `valutazione/riservato/` |

Le 30 coppie del job 31850 (`data/pilota-1/sviluppo-1`, chiavi `pilota1-sviluppo-*`) restano diagnostica già esaminata e
non entrano nelle stime. Le due varianti di ogni coppia stanno nello stesso insieme.
1. **Separazione per geometria.** Conta l'istanza di `pilota1.instance` di entrambe le varianti: per le coord R e
   coordinate dei punti, per le intersezioni la coppia non ordinata di formule. Un solo insieme di istanze usate copre
   tutti gli insiemi e i compiti. Sono escluse le istanze del corpus v4 (19.706), del dev di candidato-3 (1105, tutte
   dentro il corpus) e delle 30 coppie del job 31850 (60). Sul manifest finale le 6300 istanze sono distinte e tutte le
   intersezioni fra insiemi e con le esclusioni sono vuote. Lo script storico usava un prefisso fisso e ricreava `used` a
   ogni esecuzione; un nuovo insieme va generato con `--escludi` degli insiemi precedenti.
2. **Gruppi indipendenti per le stime.** Le unità sono le coppie, con una domanda per scena.
3. **Scene nuove e stili riservati.** Ogni insieme ha le due famiglie DejaVu quasi a metà, quindi il riservato misura scene
   nuove negli stili del training. Uno stile tenuto fuori dal training resta una scelta di Davide e richiederebbe un
   altro riservato.
4. **Risposte bilanciate.** Quadranti e transizioni delle intersezioni sono in parti uguali; per `coords` lo sono asse e
   verso, con R a un terzo ciascuno. Le scene `coords` che richiedono di contare tacche senza numero sono 4 in
   addestramento (2 coppie con R = 8 e x dispari) e 0 in sviluppo e riservato. Si riportano a parte.
   **Nessun esempio di sviluppo o di test richiede di contare tacche senza numero per ricavare una coordinata.** Nel
   manifest del job 31880 le coordinate del punto chiesto si leggono entrambe da un numero in 300 scene `coords` di
   sviluppo su 300 e in 600 riservate su 600 (`insiemi.<insieme>.coords.lettura_coords` = `numero/numero`,
   `scene_con_tacche_da_contare` = 0); `quadrant` e `intersections` non chiedono coordinate.
5. **Numerosità:** 600, 150 e 300 coppie per compito, come chiesto da Davide. Con 300 coppie riservate la semiampiezza al
   95% è di circa 5,7 punti a un'accuratezza del 50%. Gli insiemi di QA singole proposti nella versione precedente (600
   riservate e 300 di sviluppo per compito) non sono stati generati: il confronto usa le coppie.
6. **Casi limite delle intersezioni.** Il gold è giusto sul disegno, ma ci sono incroci sotto 10° (minimo 2,9°) e quasi
   contatti sotto 5 px. Hanno almeno una variante sotto 10° o 5 px 8 coppie riservate su 300, 5 di sviluppo su 150 e 30
   di addestramento su 600. Tenerli, filtrarli o guardarli è una decisione da prendere prima dei training (§10).
   - **Revisione visiva cieca predisposta** (pacchetto `809cc3e7`, `revisioni/revisione-intersezioni-01/` sul Mac). Il
     job 31895 (`scripts/pilota1_revisione_selezione.py`) ha ritrovato le 5 coppie di sviluppo segnalate dal job 31880
     (4 incroci sotto 10°, il minimo a 4,4°, e un quasi contatto a 3,5 px) e ha scelto a caso 5 coppie di controllo non
     segnalate, una per ciascuna con la stessa transizione di risposte, così conteggi e risposte hanno la stessa
     distribuzione nei due gruppi.
   - Il pacchetto (`scripts/revisione_conteggio.py`) mostra le 20 immagini alla risoluzione nativa, con ID opachi,
     ordine mescolato e la sola domanda; si risponde con un conteggio intero oppure «indeterminabile». Motivo della
     selezione, misure e risposte stanno solo nella chiave (`rapporti/revisione-intersezioni-01-chiave/` sul Mac).
   - Le 8 coppie segnalate del riservato restano intatte: lo script legge solo le righe di sviluppo di `intersections`.
   - **Esito della revisione** (consegna di Davide del 2026-11-30, `rapporti/esiti-revisione-intersezioni-01/` sul Mac,
     esportazione sha256 `812ce8a9…`). Il confronto per ID con la chiave, ricontrollato sull'esportazione originale, dà
     20/20 immagini e 10/10 coppie concordi alla prima risposta, con 0 indeterminabili e 0 modifiche:
     | Gruppo | Immagini concordi | Coppie con entrambe concordi | Indeterminabili |
     | --- | ---: | ---: | ---: |
     | segnalate (angolo sotto 10° o distanza sotto 5 px) | 10/10 | 5/5 | 0 |
     | controlli con le stesse transizioni | 10/10 | 5/5 | 0 |
   - **Decisione di Davide del 2026-12-01.** Le coppie segnalate restano nel punteggio primario e gli split del job 31880
     non cambiano. Il risultato sul gruppo delle segnalate si riporta anche a parte, col suo denominatore: 5 coppie di
     sviluppo e 8 riservate, tutte di `intersections` (`pilota1_punteggio.py --coppie`, §7.4).
   - **Limiti:** un solo lettore, sui PNG nativi, su un campione mirato dello sviluppo. La prestazione dei tre encoder
     sulle figure difficili resta da misurare.
7. **Ingressi del modello:** solo immagine e domanda. I pacchetti di valutazione hanno ID opachi (`limite_vl.cieco`) e
   immagini con gli stessi byte, senza metadati. La chiave sta in `data/pilota-1/insiemi-1-chiave/`, fuori dalla cartella
   degli ingressi.

### 7.2 Coppie con la stessa domanda e risposte diverse

Contratto (`pilota1.pair_contract`, esteso dal job 31850):
- stessa domanda, risposte diverse, immagini diverse;
- un solo dettaglio cambiato;
- entrambe le varianti approvate dal checker;
- coppia nello stesso split.

| Compito | Variante b | Risposte | Bilanciamento |
| --- | --- | --- | --- |
| `quadrant` | il punto chiesto riflesso su un asse, senza la retta; supera anche il contratto storico di `scripts/synth_candidate.py` | il quadrante cambia sempre | quattro quadranti per due assi |
| `coords` | il punto chiesto spostato di un passo numerato lungo un asse, nello stesso quadrante, a ≥ 2 dagli assi e dagli altri punti | cambia una coordinata | x e y, verso + e − |
| `intersections` | un solo coefficiente di un solo grafico: il segno di a o il termine costante. Entrambe le varianti rispettano i margini | conteggi diversi | le sei transizioni fra 0, 1 e 2, per quanto si può |

**Misure:** accuratezza di coppia, cioè coppie con entrambe le risposte giuste diviso coppie; accuratezza per variante;
quota di cambi, cioè coppie in cui la risposta del modello cambia. Un modello che non guarda l'immagine, con decodifica
deterministica, dà la stessa risposta alle due varianti e ha accuratezza di coppia 0 per costruzione. Chi tira a caso in
modo uniforme ottiene 1/16 su `quadrant`, 1/9 su `intersections` e quasi 0 su `coords`. Si riportano intervalli esatti per
compito e per transizione. La soglia di riuscita si fissa con Davide prima dei risultati comparativi (pipeline §15.2).

### 7.3 Controlli senza informazione visiva

| Condizione | Che cosa misura | Quando |
| --- | --- | --- |
| T0, senza modello | prior delle etichette di training: classe più frequente, caso uniforme (25% `quadrant`, 33% `intersections`, quasi 0 `coords`), regola per lettera del punto come in S2 §2.14 | sui dati, prima del training |
| T1, senza immagine | stesso prompt senza immagine a Violetto congelato: indizi nel testo e prior del decoder | una volta, perché il decoder non cambia |
| T2, immagine neutra | immagine bianca della stessa dimensione attraverso encoder e proiettore addestrati: ciò che il canale visivo ha imparato senza contenuto | per ogni run e checkpoint valutato |

- **Guadagno visivo:** accuratezza con l'immagine meno la migliore di T0, T1 e T2, per compito e sugli stessi elementi. Il
  confronto con T2 è appaiato (McNemar esatto).
- **Risposta aperta come misura primaria**, anche per le coordinate. I distrattori del generatore dipendono dal valore
  corretto. Una prova a scelta forzata, se serve, usa un insieme di opzioni comune alle due immagini della coppia e misura
  prima quanto si deduce dalle sole opzioni.
- **Prompt di training.** Il loader attuale mette fino a 5 domande della stessa scena in un prompt, e le risposte di
  `side_x`, `side_y` o `coords` sullo stesso punto determinano il quadrante (come `has_type` e `count_type` in S2 §2.14).
  Nel pilota c'è una domanda per esempio.
- **T2 predisposto.** `valutazione/<insieme>/ingressi_neutri.jsonl` ha gli stessi ID e domande degli ingressi veri,
  con un'immagine bianca della stessa dimensione (`neutre.tar`, 49 dimensioni). `pilota1_correttore.immagine_neutra` la
  genera anche al volo.

### 7.4 Correttore delle risposte e metrica per coppie

È implementato in `src/limite_vl/pilota1_correttore.py` e collaudato prima di vedere gli esiti in
`tests/test_pilota1_correttore.py`. La versione del 2026-11-30 sera (commit `ad71789`) corregge l'interpretazione delle
risposte e la metrica; i test sono passati nel job 31895 (§10).
- **Risposta finale prima di `\boxed{}`:** se c'è `</think>`, conta solo il testo dopo l'ultimo `</think>`, e un `\boxed{}`
  nel ragionamento non conta (`<think>\boxed{1}</think>2` vale 2). Poi l'ultimo `\boxed{}` della risposta finale, se c'è,
  e la prima riga, senza punteggiatura finale. Un `<think>` mai chiuso o un `\boxed{` senza chiusura lasciano senza risposta
  finale, e l'esito è non interpretabile. Il prompt di valutazione è una domanda alla volta; il contratto D3 resta aperto.
- **Alternative escluse e risposte in conflitto.** Un valore preceduto da una negazione (not, no, never, neither, nor,
  n't, rather than, instead of, …), separato da lei solo da parole di raccordo, è un'alternativa esclusa. Un solo valore
  affermato è la risposta: «second quadrant, not the third» vale il secondo. Solo esclusioni non identificano nulla: «Not
  in the second quadrant» è non interpretabile. Due valori affermati diversi sono in conflitto e valgono errore.
- **`quadrant`:** da `first` a `fourth`, `1st`..`4th`, un numerale romano o una cifra accanto a «quadrant» (I solo dopo
  «quadrant» e in fondo alla frase, perché altrimenti è il pronome) o come risposta intera.
- **`coords`:** coppie di interi fra parentesi, `x = .., y = ..` e, se mancano, una coppia senza parentesi; meno Unicode
  normalizzato, ordine `(x, y)`, l'inverso è errore con motivo «coordinate invertite». `x=-4, y=-6 or (1, 2)` è in
  conflitto. Una coordinata etichettata da sola deve concordare con la coppia affermata: `(-4, -6), but x = 1` è in
  conflitto, `(-4, -6), so x = -4` vale (−4, −6) (commit `5ba92c8`). Un decimale rende la risposta non interpretabile.
- **`intersections`:** cifre o parole, «no intersections», «do not intersect», «never intersect». «two graphs» e simili,
  coppie fra parentesi e coordinate etichettate non sono conteggi. Un intero negativo (`-2`) rende la risposta non
  interpretabile. Lo stesso vale per un conteggio non esatto: un qualificatore prima del numero (more, fewer, less o
  greater than, at least, at most, up to, over, under, about, around, approximately, roughly, nearly, almost), oppure
  «or more», «or fewer», «+» dopo. Così `more than 2 intersections` non riceve credito, mentre `exactly 2
  intersections` vale 2 (commit `5ba92c8`). Conta solo il tratto disegnato.
- **Esiti:** `corretto`; `errato`, cioè diverso dal gold o in conflitto; `non interpretabile`, cioè formato non
  riconosciuto, solo esclusioni, decimali, conteggio negativo o non esatto, risposta finale mancante; `mancante`, cioè
  nessuna predizione per l'ID. Gli ultimi tre contano come errori e si riportano separati (pipeline §5.10.4).
- **Collaudo:** 59 controlli, con le forme già accettate, tutte le risposte canoniche dei tre compiti (4 quadranti,
  conteggi da 0 a 5, coppie con coordinate da −9 a 9), le regressioni del 2026-11-30 e quelle del 2026-12-01.
- **Metrica primaria** (`metriche_esecuzione`): parte dall'elenco degli ID opachi attesi, letto dalla chiave del pacchetto
  (`attesi_da_chiave`), 150 coppie per compito sullo sviluppo e 300 sul riservato. Una coppia è corretta solo se lo sono
  entrambe le varianti, e il denominatore resta quello delle coppie attese. Un'esecuzione con predizioni mancanti, anche
  di una coppia intera, risulta incompleta. Sono rifiutati ID duplicati o inattesi e campi diversi da id, testo, eos e
  token_generati. Per compito: coppie corrette con intervallo esatto di Clopper-Pearson al 95%, accuratezza per variante,
  esiti, motivi e quota di risposte che cambiano.
- **Punteggio dopo l'inferenza:** `scripts/pilota1_punteggio.py` unisce le predizioni con l'ID opaco alla chiave; il
  riservato si apre solo con `--conferma-riservato`.
- **Coppie segnalate:** con `--coppie` la stessa metrica si riporta anche sulle coppie di `intersections` segnalate per
  un angolo sotto 10° o una distanza sotto 5 px in una variante (`pilota1_dati.coppie_segnalate`, stessa regola della
  selezione del job 31895), col loro denominatore: 5 sullo sviluppo e 8 sul riservato. Restano nel punteggio primario
  (§7.1.6).

## 8. Protocollo dei tre addestramenti brevi

Tre run, uno per encoder, che differiscono solo per l'encoder e per la larghezza d'ingresso del proiettore.

| Elemento | Uguale nei tre run |
| --- | --- |
| Decoder | Violetto `b1f3d572`, congelato |
| Encoder | preaddestrato e congelato, alla revisione di §2.1, in FP32 (`vision_precision: "fp32"`), con l'ordine delle patch proprio dell'encoder |
| Decoder in precisione | Violetto in BF16 |
| Proiettore | nuovo per ogni run, inizializzato col seme della config, con la stessa architettura: LayerNorm per patch senza parametri appresi, poi 2×2 delle patch, poi MLP `4C → 2560 → 1280` con GELU. Ha 15,1 M parametri per SigLIP2, 11,1 M per medium e 8,5 M per tiny, più le righe addestrabili di `<\|vision_start\|>` e `<\|vision_end\|>` |
| Ingresso | politica nativa (§4.4): stessi pixel, stessa griglia e stessi token per immagine nei tre run |
| Dati | le stesse coppie di training, nuove e separate per geometria da sviluppo e valutazione (§7.1); le due varianti di una coppia nello stesso split |
| Split e valutazione | stesso sviluppo per le scelte, stesso riservato valutato una volta per run e annotato nel ledger |
| Budget | stesso numero di esempi, passi e token visivi; stesso ottimizzatore (AdamW), schedule, batch e seme |
| Contratto di risposta | lo stesso, fissato prima del training (D3) |

**Ingressi del modello.** Al modello arrivano soltanto l'immagine e la domanda. I nomi dei PNG del generatore, come
`pilota1-sviluppo-coords-08-a`, e le chiavi rivelano compito, variante e talvolta la risposta. I dati del modello passano
quindi dagli ID opachi di `limite_vl.cieco` (`write_model_inputs`), con PNG senza metadati testuali. La chiave che riporta
agli esiti resta fuori dal training e dalla generazione.

**Metrica primaria:** quota di coppie con entrambe le risposte aperte corrette, separata per `quadrant`, `coords` e
`intersections`, con intervallo esatto. **Secondarie:** accuratezza per variante, quota di cambi, accuratezza per
transizione e per sottogruppi, cioè SigLIP2 fino a 1024 patch e oltre, famiglia del font e curve entrambe nere.

**Controllo senza informazione visiva:** T1, una volta per tutti, e T2 per ogni run, con confronto appaiato (§7.3).

**Costi, per encoder:**
- parametri di encoder e proiettore;
- tempo di encoder e proiettore per immagine, a batch 1 e al batch del training;
- immagini al secondo nel training;
- tempo al primo token in generazione;
- memoria GPU di picco nel training e in generazione;
- ore GPU del run, da `sacct`.

Hardware, risoluzione, token visivi e batch vanno dichiarati.

**Scelte di Davide del 2026-11-30 per il primo confronto:** risoluzione nativa, ordine delle patch di ogni encoder,
encoder congelato in FP32, Violetto congelato in BF16, proiettore 2×2 + MLP nuovo per ogni modello e la stessa LayerNorm
per patch, senza parametri appresi, prima del 2×2 (`VLConfig.projector_input_norm: "layernorm"`, `modeling.py`). La
LayerNorm è una **scelta sperimentale comune** ai tre encoder: cambia anche il riferimento SigLIP2 implementato, che
resta disponibile con `"none"`. Le misure del primo passo (job 31878) che hanno motivato le due scelte di norm e
precisione sono queste:
1. **Norm all'ingresso del proiettore.** Kanana-2 restituisce le feature senza norm finale, perché secondo il suo codice la
   applica il merger a valle; SigLIP2 le restituisce dopo `post_layernorm`. Col proiettore attuale l'RMS delle feature è
   1,33 per SigLIP2, 4,8 per medium e 9,9 per tiny, con canali fino a 20 volte la mediana. I preattivati di fc1 superano
   \|3\| nello 0,01%, nel 28% e nel 60% dei casi. Scelta: una LayerNorm sulle feature di ogni patch prima del 2×2, uguale
   nei tre run.
2. **Precisione dell'encoder.** In TF32 le feature di Kanana si scostano da fp32 dello 0,5-1,5% in media, con singole patch
   fino a coseno 0,92 (SigLIP2: 1,2-1,3%, coseno minimo 0,987). In fp32 l'encoder costa 22-85 ms per immagine invece di
   14-57: scelta fp32 per tutti e tre. Nella precisione del run il minibatch non cambia le feature.
3. **Feature precalcolate** (ancora da decidere). Con l'encoder congelato le feature si possono calcolare una volta per
   immagine e riusare nei passi, a parità di risultato. Il trainer le ricalcola a ogni passo; si decide in base al tempo
   misurato nel primo job GPU.

**Trainer comune** (`scripts/pilota1_addestramento.py`, `src/limite_vl/pilota1_dati.py`, dal commit `ad71789`). Riusa il
percorso del job 31878: `LimiteVLProcessor` con `patch_order=model.patch_order`, patch esatte dell'immagine,
`PackedCollator` con un esempio per riga, `set_trainable("f1")`, AdamW sui soli parametri addestrabili.
- **Dati di addestramento.** Filtra `insieme == "addestramento"` in `coppie.jsonl` prima di costruire o mescolare i lotti
  e usa solo `png/addestramento.tar`, con gli sha256 verificati. Scrive le scene consumate in `consumati.tsv` e a fine
  run controlla che siano tutte di addestramento, ciascuna una volta per epoca.
- **Registro del run.** Config con tutte e sole le chiavi previste (`FORMATO_CONFIG`), checkpoint e ripresa,
  `manifest-<job>.json` ed `esito-<job>.json`. L'impronta sha256 di encoder e decoder, prima e dopo, copre parametri e
  buffer persistenti. I buffer non persistenti `_inference_*` di Violetto sono costanti bf16 derivate dai pesi, che
  train() azzera ed eval() ricalcola, e restano fuori (commit `7626628`, §10).
- **Ripresa** (commit `5ba92c8`). `passi.jsonl` e `consumati.tsv` si allineano all'ultimo checkpoint valido. I passi
  registrati dopo di esso da un tentativo interrotto passano in `passi-scartati.jsonl`, e ogni tentativo si registra in
  `tentativi.jsonl`. Il riepilogo dei tempi separa il tentativo interrotto dal costo dei passi del run. Ogni passo
  registra anche le norme del gradiente per tensore, la memoria di picco e il tempo di preparazione dei dati.
- **Valutazione.** `predici` dà al modello solo immagine e domanda degli ingressi ciechi (anche quelli neutri per T2) e
  scrive le predizioni con l'ID opaco; il punteggio si calcola dopo (§7.4).
- **Contratto di risposta provvisorio** `f1-prefill-vuoto`, quello del job 31878: prefill `<think></think>` senza label,
  risposta del gold con label. Resta da fissare con D3.
- **Decodifica di valutazione.** In bf16 la risposta greedy può dipendere dalla composizione del batch nei
  quasi-pareggi (§10). Proposta: `generazione_batch: 1` per le valutazioni ufficiali.

**Configurazione comune dei tre run** (proposta il 2026-12-01 dopo il collaudo del job 31907, approvata da Davide lo
stesso giorno; file `config/runs/pilota1-confronto-1-<encoder>.json`, identici salvo l'encoder):

```json
{"formato": "pilota1-addestramento/1", "encoder": "<siglip2|kanana-medium|kanana-tiny>", "seme": 0,
 "epoche": 3, "esempi_per_passo": 16, "lr": 0.001, "warmup_passi": 20, "schedule": "coseno",
 "betas": [0.9, 0.95], "eps": 1e-08, "weight_decay": 0.0, "grad_clip": 1.0,
 "contratto": "f1-prefill-vuoto", "risoluzione": "nativa", "vision_precision": "fp32",
 "projector_input_norm": "layernorm", "checkpoint_ogni_passi": 225, "max_nuovi_token": 32,
 "generazione_batch": 1, "valuta_sviluppo_alla_fine": true}
```

- **Passi:** 675 (3 epoche da 225 passi), con un checkpoint per epoca e la valutazione del solo checkpoint finale.
- **Memoria a 16 esempi:** circa 38–40 GiB di picco allocato e 68 GiB riservati su 93.
- **Durata stimata dei passi:** 7, 12 e 16 minuti per tiny, SigLIP2 e medium.
- **Feature dell'encoder:** ricalcolate a ogni passo, senza precalcolo.

**Protocollo di valutazione, registrato prima dei risultati** (decisione di Davide del 2026-12-01, commit che precede il
lancio dei run):
1. **Confronto.** SigLIP2 SO400M NaFlex, Kanana-2 Medium e Kanana-2 Tiny. Ogni run parte dai pesi preaddestrati
   dell'encoder e di Violetto e da un proiettore nuovo, con gli split del job 31880, lo stesso ordine degli esempi
   (seme 0) e la configurazione comune qui sopra. La configurazione non cambia dopo il primo risultato. I run vanno in
   sequenza sull'unica GPU (`slurm/pilota1_run.sbatch <encoder>`); un run interrotto riprende dall'ultimo checkpoint
   valido.
2. **Valutazione.** Checkpoint finale (passo 675). Tutte le 900 immagini di sviluppo, prima con l'immagine reale e poi con
   l'immagine bianca della stessa dimensione (T2), sugli stessi ID opachi; greedy a batch 1, al più 32 token nuovi. Il
   punteggio si calcola dopo l'inferenza con la chiave dello sviluppo (`pilota1_punteggio.py --coppie`). Il riservato
   resta chiuso.
3. **Metrica primaria per compito:** percentuale delle 150 coppie di sviluppo con entrambe le risposte corrette.
   **Metrica complessiva:** media semplice dei tre compiti. I tre compiti si riportano sempre separati.
4. **Differenze appaiate sulle stesse coppie, con intervallo al 95%** (`limite_vl.pilota1_confronto`): per compito
   l'intervallo score di Newcombe per dati appaiati (metodo 10) e il McNemar esatto; sulla media dei tre compiti
   l'intervallo MOVER costruito da quelli dei compiti.
5. **Margine pratico e decisione.** 5 punti percentuali sulla media giustificano un encoder più costoso. Il costo è
   misurato nel run: secondi dei passi di training, con memoria, valutazione e ore GPU riportate accanto. Il confronto
   va dal più costoso al meno costoso:
   - intervallo della differenza media tutto sopra 5 punti: il vantaggio giustifica l'encoder più costoso;
   - tutto sotto 5 punti: non lo giustifica;
   - se attraversa i 5 punti, la scelta resta aperta.
6. **Controlli senza informazione visiva:**
   - T0, prior delle risposte dal solo training: maggioranza per compito e per domanda, più l'atteso uniforme;
   - T1, sola domanda a Violetto congelato, una inferenza per domanda distinta, greedy a batch 1, stesso prefill;
   - T2, immagine bianca per run.
   Per immagine e per coppia; un predittore che dipende solo dalla domanda ha accuratezza di coppia 0 per costruzione.
   L'effetto dell'immagine per compito si legge da reale − T2, con intervallo appaiato, e dal confronto con T0 e T1.
7. **Da riportare inoltre:**
   - uscite vuote, troncate (senza EOS entro 32 token) e non interpretabili;
   - il risultato sulle 5 coppie di intersezioni segnalate, col loro denominatore;
   - tempi di training e valutazione, memoria di picco, ore GPU.
   La tabella si produce con `scripts/pilota1_tabella.py` (`slurm/pilota1_valutazione_cpu.sbatch`).

## 9. Proprietà verificate e da collaudare

| Proprietà | Stato | Evidenza o intervento |
| --- | --- | --- |
| Risposta giusta sul layout, nei tre compiti | verificata | 60.900 record v4 (job 30448-30449), collaudi di S2 §5, insieme di sviluppo (job 31850) |
| Conteggio delle intersezioni con un secondo calcolo | verificato | 4.449 domande su 10.000 scene (job 30448); 20 varianti (job 31850) |
| Corrispondenza fra layout e PNG, riproducibilità dalla chiave | verificata nel nuovo account | job 31850; nel job 31876 le 60 scene si ridisegnano con gli stessi byte |
| Correttezza sui pixel | parziale | revisione cieca di Davide sulle 60 scene di sviluppo, 60/60 dopo il riesame; nessuna stima |
| Leggibilità all'ingresso degli encoder | verificata sui casi di §4.3, alla nativa e a 448 | job 31876 |
| Stessi ingressi per i tre encoder, tiny uguale a medium | verificato | job 31876, §4.1 |
| Ordine delle patch fino al proiettore | verificato | job 31876, §5 |
| Coppie dei tre compiti | implementate, generate per lo sviluppo | `pilota1.py`, job 31850 |
| Insiemi di addestramento, sviluppo e riservato con istanze disgiunte | generati | job 31880, §7.1 |
| Correttore delle risposte per compito e metrica per coppie | corretti e collaudati | §7.4; regressioni e metrica dagli ID attesi nel job 31895 |
| Controllo con immagine neutra (T2) | predisposto | §7.3 |
| Leggibilità dei casi limite delle intersezioni | lette correttamente da un lettore sul campione mirato: 10/10 coppie, di cui 5/5 segnalate; le segnalate restano nel punteggio primario e si riportano a parte | §7.1.6, pacchetto `809cc3e7` |
| Esempi di sviluppo o test con tacche senza numero da contare | nessuno | §7.1.4, manifest del job 31880 |
| Pesi di Kanana-2 | scaricati col kit e verificati | 0,85 GB medium, 0,20 GB tiny; sha256 nel job 31877 e in `kanana_code.WEIGHTS_SHA256` |
| Primo passo con i pesi reali, Violetto ed encoder congelati | conforme per i tre encoder | job 31878: loss finita, gradienti, congelamento bit per bit, aggiornamento |
| Norm all'ingresso del proiettore, precisione dell'encoder | decise: LayerNorm per patch senza parametri, FP32 | §8 |
| Trainer comune con l'ordine delle patch, filtro dell'addestramento e predizioni cieche | percorso dei dati verificato su CPU (job 31895) e collaudato su GPU coi tre encoder (job 31907) | §8, §10 |
| Ripresa da un'interruzione dopo un passo registrato | verificata su CPU (adapter uguale al run intero) e su GPU con AdamW fused (passo rifatto con la stessa loss) | §10 |
| Generazione singola uguale al batch | 0/8 divergenze con SigLIP2 e medium, 2/8 con tiny, nei quasi-pareggi della numerica bf16 | §10 |
| Assenza di scorciatoie testuali per i tre compiti | misurata: T0 e T1 hanno 0 coppie corrette per costruzione; per immagine T0 al livello della maggioranza (25,0%, 2,3%, 33,3%), T1 0% (risposte troncate) | §10.1, job 31910 e 31911 |
| File di font, versioni delle librerie, testi di licenza | registrati | job 31850, §6 |
| Condizioni di Kanana per i pesi pubblicati | riportate, da applicare alla scelta dei pesi | §2.2 |
| Licenza del codice del progetto | da decidere | nessun file di licenza nel repository |
| Termini di Violetto per i pesi | da verificare | scheda del modello nello snapshot `b1f3d572` |
| Stato S2 dei tre tipi | da decidere | `ammesso` in candidato-3, non `gold_verificato` |

## 10. Stato e prossimo intervento

### 10.1 Prima tabella comparativa sullo sviluppo (2026-12-01)

Rapporto completo in `rapporti/pilota1-confronto-31915/` sul Mac; checkpoint su Lagrange in
`outputs/pilota1-confronto-1/<encoder>/`.
- **Job:** 31910 (test e T0), 31911 (T1 e verifica di `predici`), 31912 (SigLIP2), 31913 (Kanana-2 Medium), 31914
  (Kanana-2 Tiny), 31915 (punteggi e tabella), tutti COMPLETED 0:0.
- **Esecuzione:** configurazione identica nei tre run (§8), un tentativo ciascuno, scene consumate verificate, pesi
  congelati identici.
- **Verifica di `predici`** a batch 1 coi checkpoint del passo 8: ID, adapter e correttore conformi per i tre encoder.
- **T0** (dal solo training), per immagine 25,0%, 2,3% e 33,3%; coppie 0.
- **T1:** Violetto senza immagine ragiona e arriva a 32 token senza EOS in 41 domande distinte su 41, quindi 0% per
  immagine e per coppia.
- **T2:** con l'immagine bianca le due varianti ricevono lo stesso ingresso, quindi coppie 0 per costruzione;
  l'informazione sta nell'accuratezza per immagine.

| Encoder | Quadranti: coppie (immagini reali / bianche) | Coordinate | Intersezioni | Media [IC95] | Training, s | Ore GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP2 | 42/150 = 28,0% (46,3 / 24,7%) | 1/150 = 0,7% (3,7 / 0,7%) | 115/150 = 76,7% (87,7 / 32,3%) | 35,1% [31,8; 38,5] | 709,6 | 0,308 |
| Kanana-2 Medium | 17/150 = 11,3% (32,3 / 25,0%) | 0/150 = 0,0% (4,0 / 1,0%) | 104/150 = 69,3% (84,0 / 7,0%) | 26,9% [24,0; 30,0] | 939,1 | 0,393 |
| Kanana-2 Tiny | 16/150 = 10,7% (35,0 / 23,7%) | 1/150 = 0,7% (3,3 / 1,0%) | 91/150 = 60,7% (79,7 / 0,0%) | 24,0% [21,0; 27,3] | 424,8 | 0,215 |

- **Decisioni del protocollo**, sulla media, dal più costoso al meno costoso:
  - SigLIP2 − Tiny: +11,1 punti [+7,0; +15,1], «giustificato»;
  - Medium − SigLIP2: −8,2 [−12,4; −4,0], «non giustificato»;
  - Medium − Tiny: +2,9 [−0,9; +6,6], «aperta».
- **Coppie segnalate di intersezioni:** 4/5 (SigLIP2), 3/5, 3/5.
- **Uscite con l'immagine reale:** 0 vuote, 0 troncate, 0 non interpretabili su 900 per encoder.
- **L'immagine migliora davvero le risposte** sulle intersezioni (tutti gli encoder) e sui quadranti (nettamente per
  SigLIP2, appena sopra il caso uniforme per Kanana), **non sulle coordinate**: 0–1 coppie su 150 e 3–4% per immagine per
  tutti, con risposte che cambiano con l'immagine ma valori sbagliati.
- **Encoder per il prossimo esperimento: SigLIP2.**
  - Vantaggio oltre il margine su Tiny, con costo di training di circa 1,7 volte e la stessa memoria; Medium è dominato.
  - Limiti: un seme, solo lo sviluppo, un generatore; la conferma su grafici indipendenti resta da fare.

### 10.2 Da decidere con Davide

1. **Coordinate.** Il fallimento comune è il primo punto per il prossimo esperimento: più dati o passi, adattamento del
   decoder, verifica della lettura dei numeri delle tacche alla risoluzione nativa. Dopo l'esperimento del §10.3 la
   proposta era un solo run col decoder adattabile (§10.3, «Esito»). *Superata dalla decisione di Davide del
   2026-12-01:* il passo successivo è il primo run F1 col solo proiettore e i delimitatori, con SigLIP2 e Violetto
   congelati (§11).
2. **Contratto di risposta (D3):** usato il provvisorio `f1-prefill-vuoto`.
3. **Riservato:** quando e per quale configurazione si apre, una volta per run.
4. **Conferma su grafici prodotti indipendentemente,** prima di scegliere l'encoder per tutto Limite-VL (§1).
5. **Sottogruppi non ancora analizzati:** SigLIP2 fino a 1024 patch e oltre, famiglia del font, curve entrambe nere.

### 10.3 Coordinate: esperimento di sola inferenza (protocollo registrato prima dell'inferenza, 2026-12-01)

**Domanda.** SigLIP2 (run 31912, checkpoint `passo-000675`) sbaglia le coordinate perché non localizza il punto nominato
o perché non legge i numeri degli assi? Riferimento sullo sviluppo:
- entrambi i segni giusti in 148/300 immagini, entrambi i valori esatti in 11/300, coppie esatte 1/150;
- quando il punto si sposta di una tacca, stessa risposta in 94/150 coppie;
- x giusta 61/300, y giusta 65/300; spostamento riprodotto esattamente in 5/150 coppie.

Questi valori, ricalcolati dalle predizioni del run e dal punteggio del job 31915, li deve riprodurre il percorso
dell'analisi.

**Esempi.** Tutte le 150 coppie `coords` dello sviluppo del job 31880 (300 immagini), con i loro ID opachi. Le scene si
ridisegnano dalla specifica di `coppie.jsonl` con lo stesso renderer (`synth.render`, nuovo argomento facoltativo
`post_draw`); senza intervento il disegno è uguale byte per byte al PNG degli insiemi e del pacchetto, e lo si verifica.
Le varianti stanno in una cartella separata; gli originali restano dove sono.

**Condizioni** (`src/limite_vl/pilota1_varianti.py`):
1. **Originale:** le predizioni del run 31912 sullo sviluppo, riusate dopo la verifica degli ID (300 ID coords, unici).
   Gli esiti devono coincidere con il punteggio del job 31915: 11/300 immagini e 1/150 coppie esatte.
2. **Punto evidenziato:** un anello rosso (`#d62728`) vuoto attorno al solo punto nominato nella domanda, con raggio
   della linea di 7 px e spessore di 1,2 px, uguale in pixel per tutti gli esempi. Sta sopra il marcatore e sotto i
   testi. Lettera e marcatore del punto devono restare visibili, ed è un controllo bloccante (emendamento sotto): fra le
   parti piene dell'anello e dell'oggetto, cioè i pixel cambiati di almeno metà dell'intensità, almeno un pixel libero;
   fra le sfumature dell'antialiasing nessun pixel in comune. Se l'anello raggiunge un altro testo o marcatore, o ricopre
   pixel già disegnati, l'immagine si segnala.
3. **Numeri ingranditi:** i numeri delle tacche di entrambi gli assi, segno meno compreso, con il carattere moltiplicato
   per un solo fattore. Restano invariati l'ancoraggio dei numeri, le tacche, la scala, i punti, le lettere e le
   dimensioni del PNG.
   - **Regola del fattore, fissata nel codice prima di guardare le immagini di sviluppo** (`scegli_fattore`): il più
     grande fra 2, 1,75, 1,5 e 1,25 senza conflitti bloccanti nuovi in nessuna delle 300 immagini; se nessun candidato
     è pulito, 1,25, con le immagini interessate segnalate.
   - **Conflitti bloccanti:** due numeri dello stesso asse a meno di 0,3 em (uno spazio tipografico); un numero che tocca
     un'altra scritta o un marcatore; un numero fuori dall'immagine. Le scritte si misurano sulla fascia d'inchiostro,
     dalla linea di base all'altezza delle maiuscole.
   - **Vicinanze:** una distanza entro 0,3 em da una lettera, un marcatore o un numero dell'altro asse si segnala, senza
     bloccare.
   - Su 60 scene di prova generate fuori dagli insiemi, a 1,25 restavano 2 scene con una lettera a contatto con un
     numero, contro 5 a 1,5 e 19 a 2. Il fattore effettivo lo sceglie la regola sulle 300 immagini, nel job di
     preparazione, e lo registra nel manifest.

**Controlli della preparazione**, per ogni immagine (job CPU, `scripts/pilota1_coords_varianti.py prepara`):
- ID, scena, coppia, domanda e risposta attesa uguali nelle tre condizioni e nella chiave, con lo sha256 di ogni
  immagine;
- layout invariato fuori dagli oggetti modificati e pixel cambiati solo nella zona dell'intervento;
- coordinate rilette dal disegno (`synth_check.axis_value`) uguali alla risposta attesa, nell'originale e coi numeri
  ingranditi;
- pacchetti riletti dal disco.

Un controllo bloccante fallito ferma l'esperimento prima dell'inferenza.

**Inferenza** (job GPU, `predici --pacchetto`):
- **Ingresso:** il modello riceve solo immagine e domanda, alla risoluzione nativa, con lo stesso prompt e lo stesso
  prefill (`f1-prefill-vuoto`);
- **generazione:** greedy, batch 1, al massimo 32 token nuovi;
- **predizioni:** 600 nuove, 300 per variante.

Per controllare il percorso, si rigenerano dal checkpoint anche le prime 20 immagini originali nell'ordine mescolato del
pacchetto e si confrontano con le predizioni del run, prodotte dal modello in memoria a fine training.

**Analisi** (job CPU, `analisi`, correttore `pilota1_correttore`), per condizione:
- su 300 immagini: x giusta, y giusta, entrambi i segni giusti, entrambi i valori esatti;
- su 150 coppie: coppie con entrambe le varianti esatte, coppie con la stessa risposta, coppie con lo spostamento del
  punto riprodotto esattamente.

Ogni variante si confronta con l'originale sugli stessi ID:
- guadagni e peggioramenti;
- differenza della quota di immagini esatte, con intervallo al 95% che tiene insieme le due immagini di ogni coppia
  (differenze per coppia, t con 149 gradi di libertà), e test dei segni esatto sulle coppie;
- differenza delle coppie esatte con l'intervallo di Newcombe;
- sensibilità senza le coppie segnalate per quella variante.

**Lettura dei risultati, fissata prima dell'inferenza.** Un intervento aiuta se l'intervallo al 95% della differenza
delle immagini esatte, su tutte le 150 coppie, esclude lo zero a favore della variante.
- **Aiuta solo l'anello:** il collo di bottiglia è trovare il punto nominato.
- **Aiutano solo i numeri:** è la lettura dei numeri.
- **Aiutano entrambi:** contano entrambi, e le dimensioni degli effetti dicono quale pesa di più.
- **Non aiuta nessuno dei due:** nessuno dei due interventi basta; restano aperte entrambe le spiegazioni e la
  traduzione dalla posizione al valore.

I segni, le coppie ripetute e lo spostamento riprodotto servono a descrivere il meccanismo, non a decidere.

**Emendamento prima dell'inferenza (2026-12-01, dopo il job CPU 31925, che non ha prodotto predizioni).**
- **Cosa è successo:** il primo controllo bloccante dell'anello chiedeva che l'anello non toccasse la fascia
  d'inchiostro della lettera. La fascia è un rettangolo che comprende anche gli spazi laterali del carattere. La
  preparazione si è fermata su 3 immagini su 300 (YYF7U, HNNU9, RWXPU): punti sul bordo destro (x = 8 con R = 8), con
  la lettera spostata a sinistra. Lì l'anello passa nell'angolo vuoto del rettangolo, a 6,5–7,4 px dal centro, senza
  ricoprire alcun pixel. Ingrandite, le tre immagini mostrano spazio bianco fra anello e lettera.
- **Cosa cambia:** il controllo usa i pixel effettivi, con la regola scritta al punto 2; lo stile dell'anello resta
  uguale. La soglia di metà intensità serve perché le sfumature del marcatore e dell'anello distano 1 px in tutte le
  80 immagini di prova, anche con lo spazio bianco visibile. Con quella soglia le distanze minime nelle 80 immagini
  sono 2,2 px dal marcatore e 4,2 px dalla lettera.
- **Esiti del job 31925 sul resto, che sono deterministici:** tutti gli altri controlli superati. La regola del
  fattore dà 1,25: i conflitti bloccanti riguardano 127 immagini a 2, 46 a 1,75, 14 a 1,5 e 6 a 1,25. Fra immagini con
  conflitti e con vicinanze ne restano segnalate 12, in 6 coppie. Nessuna immagine segnalata per l'anello. Ne segue un
solo esperimento di training, proposto nel rapporto e da approvare con Davide. Nuovo training, riservato e push restano
fuori da questa esecuzione.

**Esito (2026-12-01, job 31928 preparazione, 31929 inferenza GPU, 31930 analisi, 31931 descrittive; rapporto in
`rapporti/pilota1-coordinate-31930/` sul Mac).**
- **Preparazione:** conforme dopo l'emendamento, con fattore dei numeri 1,25. Le 12 immagini segnalate per i numeri sono
  in 6 coppie; nessuna immagine è segnalata per l'anello.
- **Percorso:** l'originale riproduce il job 31915 su tutti i 300 ID, e i 20 testi rigenerati dal checkpoint sono
  identici a quelli del run.

| Condizione | x | y | Segni | Esatte | Coppie esatte | Stessa risposta | Spostamento giusto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Originale | 61 | 65 | 148 | 11 | 1 | 94 | 5 |
| Punto evidenziato | 70 | 75 | 182 | 21 | 3 | 96 | 4 |
| Numeri ×1,25 | 58 | 67 | 141 | 15 | 2 | 93 | 6 |

Immagini su 300, coppie su 150.
- **Punto evidenziato − originale:** immagini esatte +3,3 punti [+0,9; +5,7], 11 guadagni e 1 peggioramento, p dei
  segni 0,012; coppie esatte +1,3 [−1,2; +4,8].
- **Numeri − originale:** +1,3 [−0,7; +3,4]. Senza le 6 coppie segnalate, +1,4 [−0,8; +3,6].
- **Lettura secondo la regola registrata:** aiuta solo l'anello, quindi trovare il punto nominato è un collo di
  bottiglia. È però piccolo: con l'anello restano sbagliate 279 immagini su 300 e la quota di coppie con la stessa
  risposta non cambia.
- **Descrittive decise dopo i risultati:**
  - le risposte si concentrano su valori frequenti e pari;
  - con R = 6 le esatte sono 0 su 100 nell'originale e con l'anello;
  - le risposte uguali alle coordinate di un altro punto della scena sono al livello del caso.
- **Conclusione:** manca la traduzione dalla posizione del punto ai numeri degli assi. Le cifre ingrandite del 25% non
  aiutano, quindi la leggibilità non sembra il limite; l'associazione fra posizione e numero resta aperta.
- **Proposta di training (una, da approvare con Davide):** il run 31912 col decoder Violetto addestrabile (fase `f2` di
  `modeling.set_trainable`, learning rate separato e basso), con tutto il resto uguale. Va ripetuta la diagnostica a tre
  condizioni sul nuovo checkpoint. Richiede codice nel trainer del pilota e la verifica dei termini di Violetto per i pesi
  modificati. *Superata il 2026-12-01: Davide ha deciso di tenere congelati SigLIP2 e i pesi originali di Violetto e di
  addestrare proiettore e delimitatori su un mix F1 più ampio (§11). La proposta resta qui e nel rapporto 31930 come
  storia.*

## 11. Primo run F1: proiettore e delimitatori (preparato il 2026-12-01, da avviare)

**Decisione di Davide del 2026-12-01.** SigLIP2 SO400M NaFlex e i pesi originali di Violetto restano congelati. Si
addestrano il proiettore 2×2 + MLP, inizializzato da zero, e i due vettori dei delimitatori dell'immagine
(`vision_token_embeds`, dalle righe di `<|vision_start|>` e `<|vision_end|>`), come nel run 31912, che resta il
riferimento. La proposta di scongelare subito Violetto (§10.3) è superata.

### 11.1 Dati disponibili sul nuovo account

- **Manifest `synth-v4-candidato-3`:** `data/manifests/synth-v4-candidato-3`, `manifest.json` `95a4ac34…`, 60.900 record.
  Verificati dal job 31948:
  - record, gruppi e split;
  - file derivati `keys/`;
  - politica delle domande, con `function/exists` escluso.
- **Shard v4:** 6 di train (60.000 record), uno di test e uno di coppie, 936 MB, tutti presenti e uguali agli sha256
  del manifest.
- **Record di train:** 54.337 ammessi, uno in quarantena, in 49.276 gruppi. I record di un gruppo hanno lo stesso
  stato della scena e cambiano solo nel disegno: 4.984 dei 5.061 in più sono di funzioni, 77 di poligoni.
  Una passata su scene distinte usa quindi **49.276 scene**, una per gruppo: meno delle circa 50.000 dell'obiettivo
  perché il manifest non ne ha di più.
- **Dev:** 2.870 record ammessi, quindi 2.608 scene.
- **Test e coppie:** restano valutazione riservata.
- **Termini degli asset (§6):** coprono tutto il mix, perché poligoni e forme escono dallo stesso renderer (matplotlib,
  DejaVu, Pillow, numpy, nessuna immagine esterna). Restano aperti i punti già elencati: avviso DejaVu, licenza del
  codice del progetto, termini di Violetto per i pesi.

### 11.2 Mix: una domanda verificabile per scena (`limite_vl.f1_mix`)

- **Candidati di ogni scena:** i compiti ammessi dal record, con almeno una domanda, tolto `function/exists`.
- **Quote:**
  - capacità con quote uguali, salvo le domande sì/no sulle etichette presenti, a mezza quota;
  - compiti con quote uguali dentro la capacità;
  - le scene, nell'ordine di sha256(«f1-proiettore-1/» + chiave), vanno al compito disponibile più in ritardo sulla
    sua quota;
  - la domanda dentro il compito si estrae dalla chiave.
- **Effetto:** pair_lr e pair_ud, che hanno una domanda per ogni coppia di punti e sono i tipi più frequenti nei record
  (116.200 e 115.640 domande ammesse), pesano come gli altri compiti della loro capacità.
- **Prompt:** la domanda aperta del generatore, con risposta breve fondata sull'immagine e lo stesso formato del pilota
  (contratto `f1-prefill-vuoto`). Formule, tabelle e pagine singole restano per un'estensione successiva.

| Capacità | Compiti (domande di train = immagini distinte) | Train | Dev |
| --- | --- | ---: | ---: |
| Misure e coordinate | coord/coords 2.398 · polygon/side_len 2.414 · polygon/angle_val 2.413 | 7.225 (14,7%) | 381 |
| Localizzazione | coord/quadrant 714 · side_x 713 · side_y 713 · polygon/highest 730 · lowest 730 · leftmost 730 · rightmost 729 · right_vertex 728 · m_side 730 | 6.517 (13,2%) | 340 |
| Relazioni spaziali | coord/pair_lr 2.398 · pair_ud 2.398 · line_on 2.397 | 7.193 (14,6%) | 378 |
| Conteggio | coord/count 1.387 · polygon/count 1.403 · shapes/count 2.496 · count_type 2.496 · function/intersections 1.101 | 8.883 (18,0%) | 471 |
| Lettura dei grafici | function/opens 1.100 · slope 1.100 · intercept 1.101 · vertex_lr 1.100 · vertex_ud 1.099 | 5.500 (11,2%) | 302 |
| Riconoscimento delle forme | polygon/shape_type 2.414 · shapes/label_type 3.507 · has_type 3.507 | 9.428 (19,1%) | 498 |
| Etichette presenti (sì/no) | coord/exists 1.135 · polygon/exists 1.151 · shapes/exists 2.244 | 4.530 (9,2%) | 238 |

- **Composizione:**
  - per famiglia: coordinate 14.253, funzioni 6.601, poligoni 14.172, forme 14.250;
  - per compito: dall'1,45% al 7,1% delle scene, con 31 compiti.
- **Immagini:** 1.155 patch medie per immagine, cioè 289 token immagine, come le 288 del 31912.

### 11.3 Verifiche (job 31945 e 31948, CPU, `slurm/f1_preparazione_cpu.sbatch`)

- **Test:** i bloccanti (`test_f1_mix.py`, trainer e correttore del pilota) sono superati, e così i test del manifest e
  della politica delle domande.
- **Lettura vera degli shard col filtro del manifest** (`Manifest.admission`, tipo synth_qa), per ognuna delle 49.276 +
  2.608 scene:
  - byte di JSON e PNG uguali al manifest;
  - pool delle domande uguale a quello registrato;
  - compito ammesso;
  - digest della domanda scelta uguale al record.
- **Separazione:** zero gruppi in comune fra train, dev e test. Zero istanze e zero PNG in comune fra train o dev e lo
  sviluppo o il riservato del pilota; dal riservato si leggono solo gli sha256 di istanza e PNG.
- **Sviluppo v4, informativo:** 256 scene di sviluppo di coordinate (81) e funzioni (175) hanno la geometria di una
  scena di train, perché il manifest separa per stato completo della scena. La chiave le segna e il punteggio riporta
  anche il sottoinsieme a geometria nuova. Lo sviluppo del pilota resta la misura pulita su geometrie nuove.
- **Percorso del trainer, 31 controlli su 31:**
  - la selezione contro il manifest (record di train ammessi, un record per gruppo, compito ammesso, conteggi);
  - tutti i 49.276 PNG con gli sha256;
  - 155 esempi col processore reale, per griglia, token, label, prefill e domanda;
  - 3.080 passi, ogni scena una volta;
  - pacchetti con ID, domande e immagini uguali alle chiavi;
  - training finto col trainer vero: valutazione al passo di valutazione, interruzione con un file incompleto e
    ripresa che rifà solo quello, scene consumate uguali ai lotti.
- **Un passo del modello reale su CPU:** addestrabili i soli proiettore e delimitatori, 15.079.680 parametri come nel
  31912, con gradienti finiti e non nulli e valori cambiati; SigLIP2 e Violetto identici bit per bit.
- **Riproducibilità:** il 31948 riproduce byte per byte selezione e PNG del 31945. Il 31945 è stato ripetuto solo per
  aggiungere il segno della geometria alla chiave; le sue cartelle sono in `data/f1/prova-31945/`.

### 11.4 Ricetta (`config/runs/f1-proiettore-1-siglip2.json`, formato `limite-vl-f1/1`)

Si parte dalla config collaudata del 31912. Restano uguali:
- encoder congelato FP32, Violetto congelato BF16, LayerNorm per patch senza parametri, risoluzione nativa;
- batch effettivo 16 e seme 0;
- AdamW con lr massimo 1e-3, betas (0,9; 0,95), eps 1e-8, weight decay 0, clip 1, schedule coseno;
- contratto `f1-prefill-vuoto`, greedy a batch 1 con al più 32 token.

Batch e lunghezze uguali danno la stessa memoria e lo stesso tempo per passo misurati nel 31912. Gli scostamenti:

| Valore | 31912 | F1 | Motivo |
| --- | ---: | ---: | --- |
| Dati | 3.600 scene, 3 compiti | 49.276 scene, 31 compiti | il mix di §11.2 |
| Epoche | 3 (675 passi) | 1 (3.080 passi, ultimo lotto di 12) | una prima passata su scene distinte, senza ripetizioni |
| Warmup | 20 passi | 100 passi | la stessa frazione, circa il 3% dei passi |
| Checkpoint | ogni 225 passi | ogni 500, più i passi di valutazione e la fine | 8 checkpoint per la ripresa e le valutazioni |
| Valutazioni | sviluppo del pilota alla fine | ai passi 250, 500, 1.000, 2.000 e alla fine (3.080) | per vedere quando e su quali capacità impara |

### 11.5 Valutazione nello stesso run

Predizioni dopo i checkpoint di valutazione, con ID opachi; le chiavi si aprono solo nel job CPU di punteggio
(`scripts/f1_punteggio.py`).

| Pacchetto | Immagini | Quando | Misure |
| --- | ---: | --- | --- |
| f1-addestramento-campione | 186 (6 per compito, fisso) | sempre | accuratezza per compito e capacità sul training |
| f1-sviluppo-campione | 620 (20 per compito, stessi ID del completo) | passi intermedi | accuratezza per compito e capacità |
| f1-sviluppo | 2.608 | fine | per compito, capacità e famiglia, anche a geometria nuova |
| pilota-sviluppo | 900 (450 coppie controfattuali) | sempre | immagini e coppie con entrambe le immagini corrette per compito; confronto appaiato col 31912 sugli stessi ID (Newcombe per compito, media MOVER) |
| pilota-sviluppo-scambiate | 900, stessi ID e domande con l'immagine dell'altra variante | sempre | accuratezza con l'immagine scambiata, risposte che seguono l'immagine mostrata, differenza corretta − scambiata (Newcombe) |
| pilota-sviluppo-neutre | 900 immagini bianche | fine | T2, come nel 31912 |

Le domande di f1 sono giudicate da `limite_vl.f1_correttore`, che sui tre compiti del pilota usa i suoi parser ed è
collaudato sui gold del generatore v4. Il riservato del pilota e il test e le coppie di v4 restano chiusi.

### 11.6 Costo stimato

Le stime partono dalle misure del 31912 sulla stessa H100 NVL.
- **Training:** 1,05 s per passo da 16 esempi con circa 4.610 token immagine (qui 4.620). 3.080 passi danno circa
  54 minuti.
- **Valutazioni:** 0,172 s per predizione a batch 1 (900 in 154,8 s). Le predizioni sono 15.918:
  - 4 valutazioni intermedie da 2.606;
  - una finale da 5.494.
  In tutto circa 46 minuti.
- **Caricamenti:** modelli, 49.276 PNG (505 MB) e pacchetti, qualche minuto.
- **Totale:** circa 1 ora e 45 minuti, cioè circa 1,75 ore GPU. Il launcher chiede 4 ore e riprende dall'ultimo
  checkpoint se si rilancia.
- **Memoria:** picco atteso intorno ai 40 GB, come nel 31912.
- **Spazio:**
  - dati 553 MB, di cui 505 MB per il tar dei PNG, e chiavi 2,4 MB;
  - checkpoint 8 × 173 MB, circa 1,4 GB;
  - predizioni di pochi MB.
- **Ipotesi:** tempo per esempio come nel 31912, perché token e lunghezze sono simili (esempi di 243–461 token, media
  343). Il nodo è lo stesso o equivalente; nessuna attesa in coda è inclusa.

### 11.7 Avvio (dopo il via libera di Davide)

Dal frontend di Lagrange, nella directory `/home/lebone/vision_limite`:

```bash
J=$(sbatch --parsable slurm/f1_run.sbatch) && sbatch --dependency=afterok:$J slurm/f1_valutazione_cpu.sbatch
```

- **Uscite:** il run scrive in `outputs/f1-proiettore-1/run` (checkpoint, predizioni, registri), il punteggio in
  `outputs/f1-proiettore-1/valutazione-<job>`.
- **Interruzione:** se il run si ferma, si rilancia `sbatch slurm/f1_run.sbatch`, che riprende e completa le
  predizioni mancanti; poi si lancia il punteggio.

### 11.8 Esito del run (2026-12-01, job 31949 GPU e 31950 CPU, COMPLETED 0:0)

Avviato col via libera di Davide.
- **Esecuzione:** 1 h 40 min (1,67 ore GPU), un solo tentativo. Training 3.080 passi a 1,06 s per passo, con picco di
  memoria 43,9 GB; valutazioni 15.918 predizioni in 44 minuti.
- **Controlli del trainer:** scene consumate 49.276, ciascuna una volta; addestrabili 15.079.680 parametri; SigLIP2 e
  Violetto identici bit per bit.
- **Loss media:** 1,75 nei primi 100 passi, poi 0,74, 0,54, 0,39 e 0,31 negli ultimi 1.080.
- **Dati leggeri:** rapporto in `rapporti/f1-run-31949/` sul Mac; checkpoint su Lagrange in
  `outputs/f1-proiettore-1/run/checkpoint/`.

| Passo | Sviluppo v4, media dei compiti (campione; completo alla fine) | A geometria nuova | Pilota: coppie quadrant / coords / intersections | F1 − 31912, coppie [IC95] |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 35,2% | 34,9% | 0,7 / 0,0 / 2,0% | −34,2 [−37,6; −30,5] |
| 500 | 36,5% | 33,4% | 0,0 / 0,0 / 1,3% | −34,7 [−38,1; −30,9] |
| 1.000 | 50,6% | 51,0% | 0,0 / 0,0 / 7,3% | −32,7 [−36,3; −28,7] |
| 2.000 | 57,1% | 58,5% | 1,3 / 0,0 / 6,0% | −32,7 [−36,2; −28,7] |
| 3.080 | 62,3% | 62,0% | 4,0 / 0,0 / 10,7% | −30,2 [−33,9; −26,1] |

- **Sviluppo v4 alla fine, per capacità:**
  - conteggio 87,9%, riconoscimento delle forme 86,9%, lettura dei grafici 75,8%;
  - relazioni spaziali 65,3%, misure e coordinate 57,2%;
  - etichette presenti 48,3%, localizzazione 38,8%.
- **Cosa impara:** conteggi e forme (shapes/count 131/131, has_type 185/185, shape_type 123/128), numeri scritti nella
  figura (angle_val 126/127, side_len 91/128), grafici (opens 61/61).
- **Cosa non impara**, al livello del caso o sotto:
  - legare una lettera a una posizione: domande «c'è un punto/una forma chiamata X?» 115/238; pair_lr 65/126, pair_ud
    61/126; side_x 21/37, side_y 20/37; quadrant 12/37; vertici estremi e m_side 3–23 su 38–39;
  - coordinate: 1/126.
- **Sviluppo del pilota alla fine, contro il 31912:**
  - immagini corrette: quadranti 30,0% (31912: 46,3%), coordinate 0,7% (3,7%), intersezioni 43,0% (87,7%);
  - risposte sbilanciate: «fourth» in 178 domande di quadrante su 300, «0» in 156 di intersezioni;
  - differenza corretta − scambiata: +4,3 punti sui quadranti, +10,3 sulle intersezioni, quindi l'immagine conta poco.
- **Lettura, non una decisione:**
  - nel mix i tre compiti del pilota hanno molte meno esposizioni che nel 31912 (quadrant 714 contro 3.600,
    intersections 1.101 contro 5.400) e scene di un'altra distribuzione;
  - il limite comune è il legame fra lettera e posizione, coerente con l'esperimento del §10.3.
  Il prossimo passo è da decidere con Davide.

## 12. Continuazione F1: AdamW contro NorMuon sul proiettore (2026-12-02, conclusa: si resta su AdamW)

**Decisione di Davide del 2026-12-01.** Si continua dai pesi del passo 3080 del run 31949 con dati più mirati e si
confrontano AdamW e NorMuon. SigLIP2 e Violetto restano congelati; si addestrano il proiettore 2×2 + MLP e i due
delimitatori. In questa sessione: NorMuon nel trainer F1, verifica contro il report di Violetto, un solo collaudo H100
dei due rami; i due run da 500 passi partono solo col via libera di Davide. Il riservato resta chiuso.

### 12.1 NorMuon contro l'Algoritmo 1 del report

Riferimento: Algoritmo 1, Appendice A, pagina 28 di arXiv 2611.21646 (PDF sha256 `03e24b82…`, letto il 2026-12-01).
`src/limite_vl/optim/normuon.py` segue le righe 1-21: Nesterov in forma EMA (1-2), Polar Express a 5 iterazioni in
bf16 coi rami delle righe 6-9 (3-12), statistiche in fp32 (13-19), weight decay cauto stretto applicato come λη² (20-21),
nessun moltiplicatore di lr legato alla forma. I coefficienti coincidono cifra per cifra con quelli di modded-nanogpt
@ `4ea6b937` (safety factor 2·10⁻², cushion 2, come dichiara il report).

**Asse.** La riga 13 fa la media di U⊙U lungo le colonne se m ≥ n, altrimenti lungo le righe: la statistica ha un valore
per ogni indice della dimensione più lunga. Per `fc1 = [2560, 4608]` e `fc2 = [1280, 2560]` è quindi una statistica per
colonna, di 4.608 e 2.560 valori (per canale d'ingresso, non per neurone d'uscita). Il modulo lo fa (`reduce="auto"`);
il commento ambiguo sulla «dimensione più lunga» è stato riscritto (`62709ac`), senza cambiare il codice.

**Riferimento indipendente** (`tests/normuon_riferimento.py`, solo codice di test; tolleranze registrate in `62709ac`
prima di eseguire): 6 passi consecutivi, gradienti fissi con scale per riga e colonna fra 0,1 e 10, rango 2 aggiunto,
diversi a ogni passo; forme di fc1 e fc2 ridotte di 16 volte, una alta, una quadrata, W_v, weight decay cauto con una
colonna nulla; confronto stadio per stadio a ingressi uguali e in traiettoria libera.

Esecuzione di riferimento nel job CPU 31978 (lagrange0, torch 2.11.0+cu129, x86-64; `normuon-algoritmo1.json` nel
rapporto); il Mac (arm64) dà valori dello stesso ordine. Errori relativi in Frobenius, massimi su 6 passi:

| Scenario | Stadi in fp32 (momento, G~, ν, Δ, ‖Δ‖ = ‖U‖) | Prodotti di Polar Express, per operazione | Polar Express contro float64 | Traiettoria libera: ν / Δ / ‖ΔW‖ |
| --- | ---: | ---: | ---: | --- |
| fc1 ridotta [160, 288] | 1,3·10⁻⁷ | 1,1·10⁻⁴ | 2,8·10⁻² | 7,7·10⁻³ / 2,4·10⁻² / 7,1·10⁻⁴ |
| fc2 ridotta [80, 160] | 1,3·10⁻⁷ | 1,5·10⁻⁴ | 3,2·10⁻² | 1,0·10⁻² / 2,7·10⁻² / 3,3·10⁻³ |
| alta [288, 160] | 1,3·10⁻⁷ | 5,0·10⁻⁴ | 2,8·10⁻² | 6,0·10⁻³ / 2,4·10⁻² / 1,5·10⁻³ |
| quadrata [96, 96] | 1,5·10⁻⁷ | 5,9·10⁻⁶ | 3,1·10⁻² | 1,5·10⁻² / 2,7·10⁻² / 2,5·10⁻³ |
| W_v, regola cols [80, 160] | 1,3·10⁻⁷ | 1,3·10⁻⁴ | 3,7·10⁻² | 1,2·10⁻² / 3,5·10⁻² / 1,9·10⁻³ |
| weight decay cauto, colonna nulla | 1,3·10⁻⁷ | 8,9·10⁻⁵ | 3,0·10⁻² | 8,7·10⁻³ / 2,6·10⁻² / 2,7·10⁻³ |
| tolleranza | 10⁻⁵ | 10⁻³ | 5·10⁻² | 10⁻¹ / 10⁻¹ / 5·10⁻² |

- **Dove iniziano gli scarti.** A ingressi uguali nessuno stadio supera la tolleranza: momento, G~, secondo momento,
  direzione e norma stanno a 10⁻⁷, le operazioni elementari di Polar Express coincidono bit per bit (0 elementi diversi)
  e la replica coincide col modulo a ogni iterazione. In traiettoria libera lo scarto nasce nell'ortogonalizzazione bf16
  (2,8-3,7·10⁻² contro float64, coseno ≥ 0,9993) e si propaga a ν e Δ; il buffer di momentum resta a 4,7·10⁻⁸ perché
  non dipende da U, e la norma dell'aggiornamento resta entro 3,3·10⁻³ perché ‖Δ‖_F = ‖U‖_F.
- **Asse sulle forme reali:** ν di 4.608 valori per fc1 e 2.560 per fc2, uguale alla media per colonna (7·10⁻⁸).
- **Weight decay cauto:** stretto; la colonna con Δ = 0 non decade.
- **Sensibilità:** l'asse sbagliato (5,1·10⁻¹), la direzione senza ρ/ρ' (56) e il Nesterov con μ e 1 − μ scambiati (9,2)
  sarebbero visti; il controllo per operazione rifiuta un Polar Express in fp32 e uno con un coefficiente alterato dello
  0,1%. Quattro iterazioni invece di cinque darebbero 4,1·10⁻¹ contro float64.
- **Coefficienti:** la mappa composta porta i valori singolari di [10⁻³, 1] (dopo il fattore 1/1,02) in [0,847; 1,141]; un
  valore di 10⁻⁴ arriva a 0,097.

**Due soglie superate e diagnosticate** (skill systematic-debugging, `63d851e`; il modulo non è cambiato):
- la soglia registrata di 10⁻² fra Polar Express del modulo e l'emulazione bf16 per intero è stata superata (fino a
  1,5·10⁻²). A ingressi identici ogni operazione coincide bit per bit, salvo rari scarti di 1 ulp nei prodotti di
  matrici (ordine di accumulo); le 5 iterazioni bf16 li amplificano. Due emulazioni valide, con accumulo float32 o
  float64, distano fino a 2,0·10⁻² negli scenari del test (sul Mac e su Lagrange), e l'errore contro float64 è lo stesso
  per modulo ed emulazione;
- la soglia introdotta dopo (per iterazione, 10⁻³ contro l'emulazione con accumulo float64) è stata superata una volta
  (1,3·10⁻³) per la stessa causa: con l'accumulo float32 del report le iterazioni del modulo coincidono spesso bit per
  bit, e dentro un'iterazione la cancellazione fra aX, bAX e cA²X amplifica l'ordine di accumulo.
- Controllo adottato, con criteri da principi primi: una replica dell'iterazione legata al modulo dall'uguaglianza
  esatta delle iterate, poi ogni operazione a ingressi identici (multipli e somme identici bit per bit, norma entro 1
  ulp, prodotti entro 10⁻³ in Frobenius). I confronti con l'emulazione per intero e per iterazione restano descrittivi.

**Precisione e rango (dal collaudo finto).** Su un gradiente di rango effettivo basso Polar Express in bf16 differisce da
float64 anche se l'implementazione coincide esattamente con l'emulazione dell'algoritmo: l'arrotondamento crea valori
singolari sopra la soglia di progetto ℓ = 10⁻³, che la mappa porta verso 1. Nel collaudo sulle matrici vere il confronto
con float64 è quindi una misura dell'algoritmo, riportata con gli spettri, non un controllo dell'implementazione.

### 12.2 NorMuon nel trainer F1 (formato `limite-vl-f1/2`, `550b9e5`)

- **Gruppi per nome**, ciascun tensore esattamente una volta:

| Ramo | Tensore | Forma | Ottimizzatore |
| --- | --- | --- | --- |
| A | projector.fc1.weight, projector.fc1.bias, projector.fc2.weight, projector.fc2.bias, vision_token_embeds | [2560, 4608], [2560], [1280, 2560], [1280], [2, 1280] | AdamW |
| B | projector.fc1.weight, projector.fc2.weight | [2560, 4608], [1280, 2560] | NorMuon (μ 0,95, β₂ 0,9, weight decay 0, `reduce` auto, senza moltiplicatore di forma) |
| B | projector.fc1.bias, projector.fc2.bias, vision_token_embeds | [2560], [1280], [2, 1280] | AdamW (stessi lr, betas, eps, weight decay e fused del ramo A) |

- **Schedule e clipping:** una LambdaLR per ottimizzatore con la stessa funzione; clipping globale a 1 su tutti e cinque
  i tensori prima dei passi.
- **Default:** i formati `pilota1-addestramento/1` e `limite-vl-f1/1` restano in AdamW, con lo stesso codice e lo stesso
  checkpoint. Nel vecchio `scripts/train_f2.py` l'adapter finiva sempre in AdamW anche con NorMuon (`extra_adamw`).
- **Inizializzazione e ripresa distinte:** `--parti-da` carica i pesi del checkpoint indicato (sha256 nella config) con
  ottimizzatore e schedule nuovi; `--riprendi` riparte dall'ultimo checkpoint del run con gli stati salvati di tutti gli
  ottimizzatori. All'avvio di un run nuovo l'impronta dei tensori addestrabili deve coincidere con quella del file.
- **Registri:** per passo e tensore, lr del gruppo, ||ΔW||_F, ||W||_F e rapporto, tempo di clipping e ottimizzatore.
- **Test CPU** (`tests/test_f1_ottimizzatore.py`): ripresa bit per bit con gli stati di NorMuon e AdamW, inizializzazione
  con passo 1 dopo il primo aggiornamento, statistica per colonna, bias e delimitatori con lo stesso lr a ogni passo.

### 12.3 Coppie con le lettere scambiate e mix (decisione di Davide del 2026-12-01; job 31978)

Generate e verificate dal job CPU 31978 (`scripts/f1_continuazione.py prepara`, commit `3afa98e`, esito conforme;
rapporto in `rapporti/f1-continuazione-preparazione-31978/` sul Mac). Dati in `data/f1/continuazione-1` (manifest sha256
`dd5e56c7…`), chiavi in `data/f1/continuazione-1-chiave`.

- **Coppie con le lettere scambiate** (`limite_vl.lettere`): stessa geometria, assi, stile e testo della domanda; le
  lettere di due punti scambiate, scelti in modo che la risposta cambi; gold ricalcolati dalle coordinate e
  dall'assegnazione delle lettere, uguali a quelli del generatore e alla lettura dai centri in pixel dei marcatori; ogni
  lettera più vicina al proprio marcatore che a ogni altro; checker sul layout per entrambe le varianti; contratto (solo
  due lettere scambiate, stessa istanza); gold letto dal correttore F1 e risposta dell'altra variante giudicata errata.
  690 coppie su 690 superano tutti i controlli.

| Insieme | quadrant | pair_lr | pair_ud | Chiavi provate | Prefisso |
| --- | ---: | ---: | ---: | --- | --- |
| sviluppo | 30 | 30 | 30 | 97 / 32 / 36 | `lettere1-sviluppo-` |
| addestramento | 200 | 200 | 200 | 518 / 234 / 240 | `lettere1-addestramento-` |

- **Bilanciamento:** in addestramento le 12 transizioni di quadrant hanno 16 o 17 coppie (risposte della variante a
  51/51/50/48, della b 50 per quadrante); pair_lr e pair_ud hanno 100 coppie per risposta della variante a. Nello
  sviluppo le 30 coppie di quadrant non si dividono in parti uguali fra 12 transizioni: 2 o 3 per transizione, risposte
  della variante a 9/9/6/6 (first, second, third, fourth) e della b 7/7/8/8; pair_lr e pair_ud 15 per risposta.
- **Regole senza immagine sullo sviluppo delle lettere** (informative): la risposta più frequente per lettera chiesta
  non risolve nessuna coppia (0/30 per compito), perché in ogni coppia la stessa domanda ha le due risposte. La regola
  per variante (a o b), che usa un'informazione che il modello non ha, resta al livello del caso: 15/30 coppie per
  pair_lr e pair_ud, 3/30 per quadrant (caso 1/12).
- **Separazione per geometria** (`pilota1.instance_digest`, uguale nelle due varianti): un solo insieme di istanze
  usate; intersezioni vuote fra addestramento e sviluppo delle lettere e di entrambi col corpus v4 (19.706 istanze), col
  dev di candidato-3 (1.105), con le 30 coppie del job 31850 (60) e con tutti gli insiemi del job 31880 (3.600 + 900 +
  1.800 istanze, del riservato solo gli sha256). Scarti in generazione: istanze escluse o già usate, e 21 candidate con
  testi sovrapposti dopo lo scambio (checker).
- **Mix dei due rami** (un solo manifest, stesso ordine):

| Origine | Coppie | Immagini = esposizioni |
| --- | ---: | ---: |
| coppie di addestramento del job 31880 (quadrant, coords, intersections) | 1.800 | 3.600 |
| coppie nuove con le lettere scambiate | 600 | 1.200 |
| selezione F1 ampia (31 compiti, in proporzione alla selezione del 31948, resti maggiori) | – | 3.200 |
| **Totale** | 2.400 | **8.000** = 500 passi × 16, una epoca, ogni immagine una volta |

  - Per compito: coord/quadrant 1.646 (1.200 + 400 + 46), coord/coords 1.356 (1.200 + 156), function/intersections
    1.272 (1.200 + 72), coord/pair_lr e pair_ud 556 ciascuno (400 + 156); gli altri 26 compiti solo dal mix ampio, da
    46 a 228 esempi.
  - Lotti: in media 9,6 esempi mirati su 16 per passo (da 4 a 15); 1.155 patch medie per immagine (da 784 a 1.600).
  - Ordine: seme 0, una epoca, flusso sha256 `11b111ca…`, registrato nel manifest e verificato dal trainer all'avvio.
  - Nessun PNG del mix nello sviluppo o nel riservato del pilota, nello sviluppo delle lettere o nello sviluppo v4.
- **Pacchetti:** `lettere-sviluppo` (180 immagini, ID opachi, varianti separate); copie byte per byte dei pacchetti F1
  (`f1-addestramento-campione`, `f1-sviluppo`, `f1-sviluppo-campione`, `pilota-sviluppo-scambiate`) e delle loro chiavi.
- **Immagini scambiate ricavate su CPU** (`f1_continuazione_punteggio.py verifica-scambiate`): sul run 31949, che le ha
  generate, le predizioni ricavate dall'altra variante della coppia coincidono con quelle generate in 900 testi su 900 a
  ciascuno dei passi 250, 500, 1.000, 2.000 e 3.080, con punteggi uguali. I due run non generano quel pacchetto.
- **Collaudo finto** sui dati veri (modelli finti su CPU): conforme.

### 12.4 Collaudo H100 (job 31979)

Un solo job GPU (`slurm/f1_continuazione_collaudo.sbatch`, commit `3afa98e`, H100 NVL, 4 min 58 s di job e 287 s di script), dopo la
preparazione (afterok). Rapporto in `rapporti/f1-continuazione-collaudo-31979/` sul Mac. **Esito: non conforme per un
solo controllo** (sotto, ripresa del ramo NorMuon); tutti gli altri controlli superati. Il job non ha avviato i run da
500 passi.

- **Disegno** (`scripts/f1_continuazione_collaudo.py`, fissato prima del job): per ramo 40 passi sui primi lotti del mix,
  con la schedule dei run da 500 (riscaldamento 25, coseno), checkpoint al passo 20; due riprese dal checkpoint del
  run continuo copiato in due cartelle, coi pesi riportati a quelli iniziali; tolleranze dichiarate: loss del passo 20
  entro 10⁻³, primo aggiornamento di ogni tensore entro 5·10⁻²; NorMuon col learning rate della regola dichiarata
  (η_B, sotto); il ramo B confrontato a ogni passo col riferimento indipendente sulle matrici vere.
- **Stessi pesi e stessi lotti:** impronta dei tensori addestrabili all'avvio `af251b9b…` in entrambi i rami, uguale a
  quella del file del passo 3080 (sha256 `fd836cd2…`); stessa sequenza di scene; SigLIP2 e Violetto con la stessa
  impronta in tutti e sei i run (due continui, quattro riprese). Le predizioni del passo 3080 su 60 immagini dello
  sviluppo del pilota ripetono quelle del 31949 in 60 testi su 60.
- **Gruppi effettivi** sulla GPU: quelli del §12.2, 15.079.680 parametri addestrabili in FP32; AdamW fused con lr
  massimo 10⁻³, betas (0,9; 0,95), eps 10⁻⁸, weight decay 0; NorMuon con μ 0,95, β₂ 0,9, weight decay 0, `reduce`
  auto.
- **Learning rate effettivo e aggiornamenti** (lr ai passi 0, 24 e 39; ‖ΔW‖_F/‖W‖_F, mediana dei passi 25-39 e passo 39):

| Tensore | ‖W₀‖_F | A: lr 0 / 24 / 39 | A: ‖ΔW‖/‖W‖ mediana / passo 39 | B: lr 0 / 24 / 39 | B: ‖ΔW‖/‖W‖ mediana / passo 39 |
| --- | ---: | --- | --- | --- | --- |
| projector.fc1.weight [2560, 4608] | 114,25 | 4·10⁻⁵ / 10⁻³ / 9,98·10⁻⁴ | 6,20·10⁻³ / 6,55·10⁻³ | 4,8·10⁻⁴ / 0,012 / 0,01197 | 4,31·10⁻³ / 4,38·10⁻³ |
| projector.fc2.weight [1280, 2560] | 60,55 | uguale | 5,89·10⁻³ / 6,68·10⁻³ | uguale a fc1 | 5,89·10⁻³ / 5,87·10⁻³ |
| projector.fc1.bias [2560] | 1,74 | uguale | 5,48·10⁻³ / 6,00·10⁻³ | come A | 6,42·10⁻³ / 6,95·10⁻³ |
| projector.fc2.bias [1280] | 1,04 | uguale | 6,04·10⁻³ / 6,58·10⁻³ | come A | 7,42·10⁻³ / 8,57·10⁻³ |
| vision_token_embeds [2, 1280] | 59,46 | uguale | 1,77·10⁻⁴ / 2,39·10⁻⁴ | come A | 2,15·10⁻⁴ / 2,52·10⁻⁴ |

  La loss del passo 0 è la stessa nei due rami (0,5409); sugli stessi lotti la differenza B − A vale in media −0,015
  nei 40 passi (da −0,112 a +0,034): un dato descrittivo su dati di training, non un criterio.
- **Ripresa.** In entrambi i rami e in entrambe le riprese: pesi caricati uguali al checkpoint, stato degli
  ottimizzatori al primo passo uguale a quello salvato (anche il buffer B e ν di NorMuon), learning rate e scene del
  passo 20 uguali, loss del passo 20 identica bit per bit (scarto 0). Primo aggiornamento dopo la ripresa:

| Tensore | A: ripresa − continuo | A: fondo fra due riprese | B: ripresa − continuo | B: fondo fra due riprese |
| --- | ---: | ---: | ---: | ---: |
| projector.fc1.weight | 4,46·10⁻³ | 4,66·10⁻³ | 3,51·10⁻² | 3,46·10⁻² |
| projector.fc2.weight | 4,84·10⁻³ | 5,18·10⁻³ | **6,42·10⁻²** | 6,42·10⁻² |
| bias e delimitatori (massimo) | 5,54·10⁻³ | 6,39·10⁻³ | 5,05·10⁻³ | 4,70·10⁻³ |

  `fc2.weight` del ramo NorMuon supera la tolleranza dichiarata di 5·10⁻² (6,42·10⁻² e 6,48·10⁻² per le due riprese):
  il controllo è registrato come fallito, senza cambiare la tolleranza a posteriori. Diagnosi: due riprese dallo stesso
  identico stato distano quanto la ripresa dal run continuo, per ogni tensore; la loss del passo è identica e le norme
  dei gradienti differiscono fra 4·10⁻⁵ e 8·10⁻⁴, quindi lo scarto nasce dal non determinismo del backward bf16, non
  dalla ripresa. AdamW lo porta allo 0,3-0,6% dell'aggiornamento; Polar Express lo amplifica al 3,5% (fc1) e al 6,4%
  (fc2) perché i gradienti hanno rango effettivo basso (sotto). Per un controllo futuro della ripresa con NorMuon il
  criterio adatto è il confronto col fondo fra due riprese, oltre ai controlli esatti sugli stati.
- **NorMuon contro il riferimento sulle matrici vere** (40 passi, gradienti veri): controlli superati; stadi in fp32
  entro 1,3·10⁻⁷ (momento, G~, ν, Δ, ‖Δ‖ = ‖U‖), prodotti per operazione entro 3,0·10⁻⁴, operazioni elementari identiche
  bit per bit, statistica per colonna (4.608 e 2.560 valori). Descrittivi: Polar Express contro float64 fino a 6,5·10⁻²
  (fc1; 37 passi su 40 entro 5·10⁻²) e 9,4·10⁻² (fc2; nessuno), con lo stesso valore per l'emulazione bf16
  dell'algoritmo; coseno minimo 0,998 e 0,996.
- **Spettri** (valori singolari di G~ normalizzati al massimo, passi 0, 20 e 39): rango effettivo 9,5-24 per fc1 (su
  2.560) e 11,6-14,2 per fc2 (su 1.280); sotto 10⁻³ del massimo 784-1.630 valori di fc1 e 380-626 di fc2. Polar Express
  ne porta sopra 0,5 da 1.071 a 1.853 (fc1) e da 679 a 966 (fc2), in float64 come in bf16: l'aggiornamento di NorMuon
  si distribuisce su molte direzioni deboli del gradiente. È una proprietà dell'algoritmo su questi gradienti, che
  spiega sia la distanza da float64 sia la sensibilità al non determinismo.
- **Riduzioni bf16:** nel job `allow_bf16_reduced_precision_reduction` = True (default di torch), `allow_tf32` = False,
  `float32_matmul_precision` = highest. Sui sei G~ salvati Polar Express dà gli stessi valori bit per bit con le
  riduzioni a precisione ridotta permesse o vietate; tempi per chiamata 1,87 / 2,04 ms (fc1) e 0,49 / 0,47 ms (fc2).
- **Costo e memoria.** AdamW: 1,169 s per passo (mediana dei passi 5-39), ottimizzatore 1,3 ms. Nel run continuo di
  NorMuon il tempo (1,548 s, ottimizzatore 321 ms) comprende il confronto col riferimento, che gira dentro
  `opt.step()`: non è il costo di NorMuon. Misure senza confronto: i passi delle riprese di NorMuon durano 1,066 e
  1,074 s (AdamW 1,050 e 1,123 s; primo passo dopo il caricamento) e Polar Express costa 2,4 ms per passo sulle due
  matrici, circa lo 0,2% del passo. Il costo per passo dei due rami si misurerà nei run da 500 passi, senza confronto.
  Picco di memoria allocata 39,8 GiB (A) e 40,6 GiB (B, col confronto).
- **Base delle lettere:** predizioni del passo 3080 sulle 180 immagini di `lettere-sviluppo` (greedy a batch 1, 24,7 s)
  in `predizioni/lettere-sviluppo-passo-003080.jsonl`, per il confronto coi due checkpoint finali; non ancora punteggiate.
- **Learning rate di NorMuon proposto: 0,014.** Regola dichiarata: η_B = media geometrica di (mediana di ‖ΔW‖/‖W‖ di A
  ai passi 25-39) × ‖W₀‖_F / √min(m, n) = 0,0140 (fc1) e 0,0100 (fc2) → 0,012. Con 0,012 NorMuon dà 4,31·10⁻³ su fc1
  (A: 6,20·10⁻³) e 5,89·10⁻³ su fc2 (A: 5,89·10⁻³): gli η che eguagliano A sono 0,0173 e 0,0120, media geometrica 0,0144
  → **0,014**. Con 0,014 l'aggiornamento relativo atteso è l'81% di AdamW su fc1 e il 117% su fc2. Il valore 0,0027
  del report (SFT del decoder) darebbe aggiornamenti 6,4 volte (fc1) e 4,4 volte (fc2) più piccoli di quelli di AdamW.

### 12.5 Configurazioni e criterio di scelta (registrato prima dei run)

**Disegno** (skill experimental-design). Due rami, un run ciascuno, appaiati per costruzione: stessi pesi iniziali,
stessi 8.000 esempi nello stesso ordine (flusso `11b111ca…`), stesso seme, stessa schedule, stesso budget e stesse
valutazioni; cambia solo l'ottimizzatore delle due matrici. Le unità di misura sono le coppie e le scene di sviluppo,
valutate da entrambi i modelli (confronti appaiati). L'unità a cui si applica il trattamento è il run: con un solo seme
per ramo gli intervalli riguardano questi due modelli rispetto al campione di sviluppo, non la variabilità fra run, che
per NorMuon il collaudo mostra non trascurabile. L'ordine dei due job è estratto con un seme documentato
(`random.Random("f1-continuazione-1/ordine-dei-run")` → 0,85: prima NorMuon, poi AdamW); il costo si misura sui passi
di ciascun run dopo i primi 5.

**Configurazioni** (`config/runs/f1-continuazione-1-adamw.json` e `-normuon.json`, formato `limite-vl-f1/2`), identiche
salvo il blocco `ottimizzatore`:
- dati `data/f1/continuazione-1` (§12.3): 500 passi a batch 16, una epoca, seme 0, ordine verificato all'avvio;
- pesi iniziali: passo 3080 del run 31949, `vl_adapter.safetensors` sha256 `fd836cd2…6ab9` (job 31977), con
  ottimizzatore e schedule nuovi;
- AdamW (tutti i tensori in A; bias e delimitatori in B): lr massimo 10⁻³, betas (0,9; 0,95), eps 10⁻⁸, weight decay 0;
  NorMuon (fc1 e fc2 in B): lr 0,014, μ 0,95, β₂ 0,9, weight decay 0, `reduce` auto, senza moltiplicatore di forma;
- schedule: riscaldamento lineare di 25 passi (5%, ottimizzatori nuovi su pesi già addestrati) e coseno fino a 0 al
  passo 500, la stessa per tutti i gruppi; clipping globale 1; checkpoint ogni 100 passi;
- valutazioni: al passo 250 `f1-sviluppo-campione` (620), `pilota-sviluppo` (900), `lettere-sviluppo` (180); al passo
  500 `f1-addestramento-campione` (186), `f1-sviluppo` (2.608), `pilota-sviluppo`, `lettere-sviluppo`; greedy a batch 1,
  al più 32 token; le immagini scambiate si ricavano su CPU (§12.3), le neutre non si generano.
- **Costo stimato per run:** 500 passi a circa 1,1 s (9-10 min), 1.700 predizioni al passo 250 e 3.874 al passo 500 a
  0,17 s (16 min), caricamenti (3-4 min): circa 30 min, 1 ora GPU per i due rami; i launcher chiedono 1 h 30.

**Criterio di scelta** (`CRITERIO` in `scripts/f1_continuazione_punteggio.py`, registrato nel commit `c7bae6c` prima
dei run):
1. **Validità:** run conformi (congelati identici, scene una volta, pesi iniziali verificati) e valutazioni complete;
   altrimenti nessuna decisione.
2. **Primario:** media sui tre compiti del pilota (quadrant, coords, intersections) della quota di coppie con entrambe le
   immagini corrette sullo sviluppo del pilota (150 coppie per compito) al passo 500; differenza NorMuon − AdamW con
   l'IC95 MOVER dalle differenze appaiate di Newcombe per compito.
3. **Tenuta:** media dei 31 compiti v4 sullo sviluppo F1 completo (2.608 scene) al passo 500; limite inferiore dell'IC95
   di NorMuon − AdamW sopra −3 punti.
4. **Costo:** mediana dei secondi per passo dopo i primi 5, NorMuon al più 1,10 volte AdamW.
5. **Regola:** NorMuon se il primario vale almeno +5 punti con IC95 sopra 0 e tenuta e costo passano; AdamW se il
   primario vale al più −5 punti con IC95 sotto 0, o se NorMuon non passa tenuta o costo; altrimenti nessun vincitore
   chiaro e si resta su AdamW, la configurazione del primo run F1. Il margine di 5 punti è quello del confronto degli
   encoder (§8).
6. **Descrittivi**, senza peso nella regola: compiti uno per uno; 90 coppie delle lettere (passo 3080 contro i due
   checkpoint finali e B contro A, coppie con entrambe le risposte corrette, intervalli esatti); differenza corretta −
   scambiata; passo 250; ciascun ramo contro il passo 3080.

**Avvio (dopo il via libera di Davide).** Dal frontend di Lagrange, nella directory `/home/lebone/vision_limite`:

```bash
N=$(sbatch --parsable slurm/f1_continuazione_run.sbatch normuon) && A=$(sbatch --parsable --dependency=afterany:$N slurm/f1_continuazione_run.sbatch adamw) && sbatch --dependency=afterok:$N:$A slurm/f1_continuazione_valutazione_cpu.sbatch outputs/f1-continuazione-1/collaudo-31979
```

- **Uscite:** `outputs/f1-continuazione-1/normuon` e `adamw` (checkpoint, predizioni, registri), punteggio e decisione in
  `outputs/f1-continuazione-1/valutazione-<job>/punteggi.json`.
- **Interruzione:** si rilancia lo stesso `sbatch slurm/f1_continuazione_run.sbatch <ramo>`, che riprende dall'ultimo
  checkpoint con gli stati salvati e completa le predizioni mancanti; poi il punteggio.

**Limiti noti.** Un solo seme per ramo. Il controllo della ripresa del ramo NorMuon è fallito per il non determinismo
amplificato (§12.4); la ripresa ripristina gli stati in modo esatto. Lo sviluppo delle lettere ha 30 coppie per compito
(intervalli larghi, circa ±17 punti) e risposte di quadrant non del tutto bilanciate (9/9/6/6). Nel collaudo il costo
per passo di NorMuon è stato misurato senza confronto solo su due passi e su Polar Express a parte.

### 12.6 Correzione del punteggio prima del confronto (2026-12-02, mentre girano i run)

Su indicazione di Davide, `scripts/f1_continuazione_punteggio.py` è stato corretto prima del punteggio dei due run. Il
criterio di scelta (§12.5: primario, tenuta, costo, regola) non cambia.
- **Tentativo completato.** Prima si leggeva il primo `esito-<job>.json` in ordine alfabetico, cioè l'eventuale tentativo
  interrotto. Ora, in ordine numerico di job, si sceglie l'esito conforme con l'addestramento completo fino al passo
  500, coerente con `tentativi.jsonl` (fine al passo finale) e `passi.jsonl` (passi 0-499 una volta ciascuno); gli altri
  tentativi si riportano.
- **Completezza degli ID.** Prima per `f1-sviluppo` bastava che il file esistesse, e una predizione mancante contava come
  errore; per le lettere si controllava solo che gli ID attesi fossero inclusi, quindi duplicati e ID inattesi
  passavano; le scambiate ricavate saltavano in silenzio gli ID senza l'altra variante. Ora ogni pacchetto, dei due run
  ai passi 250 e 500 e della base del passo 3080, deve avere esattamente gli ID della sua chiave. Un pacchetto
  incompleto non si punteggia: al passo 500 dei due run rende il confronto non valido, nella base lascia non calcolati
  i confronti col 3080.
- **Validità del confronto:** anche config uguali salvo l'ottimizzatore e la stessa sequenza di scene nei due rami.
- **Costo:** mediana dei secondi per passo senza i primi 5 passi di ciascun tentativo; per un run senza interruzioni
  coincide con il criterio registrato.
- **Verifica** (Mac e job CPU 31982, COMPLETED 0:0, commit `5172d1c`; rapporto in
  `rapporti/f1-continuazione-run-31980-31981/`):
  - test superati: completezza esatta, con un ID mancante, duplicato o inatteso; tentativo interrotto prima di quello
    completo, che la selezione precedente avrebbe scelto; ordine numerico dei job; registri incoerenti; costo per
    tentativo;
  - punteggio di punta a punta su due run finti da 500 passi: valido; non valido con un ID mancante in `f1-sviluppo`, un
    ID duplicato nelle lettere o config diverse oltre l'ottimizzatore; valido con un tentativo interrotto prima di
    quello completo;
  - sui dati veri (`verifica-completezza`): del run 31949 è scelto il tentativo completato (`esito-31949.json`, passi
    0-3080, registri coerenti) e 27 serie di predizioni su 27 hanno esattamente gli ID della chiave (tutti i pacchetti
    dei passi 250, 500, 1.000, 2.000 e 3.080, le scambiate ricavate e la base delle lettere del collaudo 31979).
- **Uso:** il punteggio finale dei due run (job 31983, §12.7) gira con questo codice; i due run hanno girato col
  commit `d7c3e25`, con lo stesso codice di training, config e launcher.

### 12.7 Esito dei due run (2026-12-02; job 31980 NorMuon, 31981 AdamW, punteggio 31983)

Avviati col via libera di Davide, NorMuon per primo (ordine estratto, §12.5), dal passo 3080 con ottimizzatore e
schedule nuovi, `--no-requeue`, commit `d7c3e25`; punteggio col codice corretto (`5172d1c`, §12.6). Rapporto in
`rapporti/f1-continuazione-run-31980-31981/` sul Mac (predizioni dei passi 250 e 500, registri, esiti, punteggio).
- **Esecuzione:** NorMuon 25 min 30 s, AdamW 24 min 1 s, COMPLETED 0:0, un solo tentativo ciascuno. Entrambi conformi:
  500 passi, ogni scena una volta (sequenza `11b111ca…` uguale nei due rami), pesi iniziali verificati (impronta
  `af251b9b…`, uguale al file del passo 3080), SigLIP2 e Violetto identici. Predizioni complete ai passi 250 (620 + 900
  + 180) e 500 (186 + 2.608 + 900 + 180), conservate in sola lettura su Lagrange.
- **Validità del confronto** (job 31983): tentativi completati, ID completi in tutti i pacchetti, config uguali salvo
  l'ottimizzatore, stessa sequenza, stesso passo finale.

| Misura | NorMuon 250 | NorMuon 500 | AdamW 250 | AdamW 500 | Passo 3080 |
| --- | ---: | ---: | ---: | ---: | ---: |
| quadrant, coppie corrette (150) | 18,7% | 22,7% | 10,7% | 21,3% | 4,0% |
| coords | 0,7% | 0,7% | 0,0% | 0,0% | 0,0% |
| intersections | 46,0% | 49,3% | 37,3% | 46,7% | 10,7% |
| sviluppo v4, media dei 31 compiti | 62,7% (campione) | 64,4% | 57,7% (campione) | 63,5% | 62,3% |
| lettere, coppie corrette su 90 | 4 | 2 | 3 | 1 | 2 |

- **Confronti al passo 500, NorMuon − AdamW (appaiati):**
  - primario: +1,6 punti [−1,1; +4,3]; quadrant +1,3 [−3,7; +6,4], coords +0,7 [−1,9; +3,7], intersections +2,7
    [−3,1; +8,4];
  - tenuta: +0,9 punti [−0,8; +2,7];
  - lettere: 2 contro 1 coppie su 90;
  - costo: mediana di 1,283 s per passo (NorMuon) contro 1,067 s (AdamW), rapporto 1,20.
- **Decisione secondo il criterio registrato: AdamW**, perché NorMuon non supera il costo. Anche con il costo superato
  il primario resterebbe sotto il margine di 5 punti, con l'IC95 che comprende 0: la regola darebbe comunque «nessun
  vincitore chiaro: si resta su AdamW».
- **Il divario di costo non viene da NorMuon:**
  - lo spiegano forward e backward (1,225 contro 1,014 s, più lenti in ogni passo), non i dati (0,052-0,053 s) né il
    passo dell'ottimizzatore (5,0 contro 0,9 ms, +4 ms);
  - i due job hanno girato su due GPU diverse del nodo: bus `C1:00.0` per NorMuon, `21:00.0` per AdamW;
  - sulla `C1` era girato anche il collaudo, dove AdamW faceva 1,169 s per passo, contro 1,065-1,067 s sulle schede
    `01` (run 31949) e `21`;
  - sulla `C1` i passi di NorMuon rallentano lungo il run (mediane da 1,20 a 1,32 s per blocco di 50), quelli di AdamW
    sulla `21` restano fra 1,05 e 1,08 s.
  Il criterio confronta il costo fra due job senza fissare la GPU: è un suo limite, che non cambia la decisione.
- **Rispetto al passo 3080:**
  - coppie del pilota +19,3 punti [+15,6; +23,1] con NorMuon e +17,8 [+13,9; +21,6] con AdamW;
  - per compito: intersections +38,7 e +36,0, quadrant +18,7 e +17,3, coords +0,7 e 0,0;
  - sviluppo v4: +2,1 [+0,2; +3,9] e +1,1 [−0,9; +3,2], quindi nessuna perdita delle capacità del primo run;
  - lettere: 0,0 [−7,5; +7,5] e −1,1 [−8,5; +6,0].
- **Uso dell'immagine:** conta su intersections e quadrant, non sulle coordinate.
  - Differenza fra immagine corretta e scambiata: intersections +55,7 (NorMuon) e +52,3 (AdamW), quadrant +27,0 e +28,7,
    coordinate +1,0 e −0,7 punti.
  - Immagini corrette sulle coordinate: 2,0% e 2,3%.
- **Lettere:** le coppie con le lettere scambiate restano al livello del caso.
  - Coppie risolte: 0-1 su 30 per compito.
  - Immagini corrette: 50-52% su pair_lr e pair_ud, 23-32% su quadrant, come al passo 3080 (47-50% e 20%).
  - Con 1.200 immagini mirate su 8.000 nessuno dei due ottimizzatori impara il legame fra lettera e posizione.
- **Contesto:** la media delle coppie del pilota (24,2% NorMuon, 22,7% AdamW) resta sotto il 35,1% del run 31912.
  Il passo successivo è da decidere con Davide.

## 13. Diagnosi delle lettere e piano F1 da zero (2026-12-02)

**Decisione di Davide.** AdamW resta l'ottimizzatore della continuazione dal passo 3080. Si vuole comunque confrontare
AdamW e NorMuon con il proiettore che parte da pesi casuali; prima di fissarne i dati si capisce perché il checkpoint
AdamW del 31981 risolve 1 coppia di lettere su 90 sullo sviluppo, con 60 `right` e nessun `left` su pair_lr.

### 13.1 Diagnosi sulle coppie viste (job 31985 CPU, 31986 GPU, 31987 CPU; commit `24942bf`)

- **Selezione** (`scripts/f1_diagnosi_lettere.py prepara`, prima di ogni predizione): 90 coppie intere fra le 600 di
  training con le lettere scambiate, con seme fisso; 30 pair_lr e 30 pair_ud con metà delle risposte della variante a
  per lato, 30 quadrant con le stesse 12 transizioni dello sviluppo (2 o 3 per transizione, dal manifest dei dati).
  Tutte le 180 immagini risultano consumate una volta dal 31981 (`consumati.tsv`, passi 0-494).
- **Inferenza:** `scripts/pilota1_addestramento.py predici` col checkpoint `passo-000500` del 31981 sulle sole 180
  immagini, con la config del run (contratto `f1-prefill-vuoto`, risoluzione nativa, greedy a batch 1, al più 32
  token), in un pacchetto con ID opachi; 23 s, nessuna risposta senza EOS. Per lo sviluppo si riusano le predizioni
  salvate dal run al passo 500. Le chiavi entrano solo nel job della tabella; il riservato resta chiuso.

| Compito | Insieme | Immagini corrette | Coppie corrette | Risposta che cambia con lo scambio | Risposte | Non interpretabili |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| pair_lr | training (viste) | 31/60 | 1/30 | 1/30 | right 59, left 1 | 0 |
| pair_lr | sviluppo | 30/60 | 0/30 | 0/30 | right 60 | 0 |
| pair_ud | training (viste) | 30/60 | 1/30 | 2/30 | above 42, below 18 | 0 |
| pair_ud | sviluppo | 27/60 | 0/30 | 3/30 | above 31, below 29 | 0 |
| quadrant | training (viste) | 20/60 | 0/30 | 3/30 | third 19, fourth 19, second 17, first 5 | 0 |
| quadrant | sviluppo | 19/60 | 1/30 | 1/30 | fourth 31, third 14, second 14, first 1 | 0 |

- **pair_lr:** `right` con gold `left` in 29 coppie viste su 30 e in 30 di sviluppo su 30; `left` con gold `right` mai.
  AdamW risponde `right` anche sulle coppie orizzontali che ha visto.
- **pair_ud:** nessun collasso, ma la risposta non dipende dal gold (sulle coppie viste above 21 e below 9 con entrambi
  i gold).
- **quadrant:** vicino al caso (15/60), nessuna coppia vista risolta.
- **Contesto sullo sviluppo:** NorMuon al passo 500 (right 49, left 11) e il passo 3080 (right 44, left 16), 0-1 coppie
  per compito.
- **Esito: il modello fallisce anche sul training**, con la distinzione per compito sopra. Scambiare le lettere cambia
  la risposta in 1-3 coppie viste su 30: le lettere non entrano nella risposta. Le domande «c'è un punto (o una figura) con l'etichetta X?»
  dello sviluppo v4 restano al caso dopo la continuazione (AdamW 33/59, 29/61, 57/118), come nel 31949: il modello non
  riconosce quali lettere ci sono, e senza riconoscerle non può legarle alle posizioni. Con risposte bilanciate e
  nessuna informazione la scelta greedy cade sul token di poco più probabile, da cui il `right` costante (lettura dei
  dati; i margini dei logit non sono misurati). Il controllo non dice quale componente perda le lettere.
- **Cambiamento più semplice alla supervisione:** una domanda nuova sulle immagini esistenti, «List the labels of the
  points from left to right.», con risposta la sequenza delle lettere ordinate per ascissa.
  - Si usano solo scene con tutte le ascisse distanti almeno 2; il gold viene dalle coordinate ed è controllato sui
    centri in pixel dei marcatori, come `lettere.da_pixel`; il correttore chiede la sequenza esatta.
  - Ogni immagine supervisiona tutte le lettere e il loro ordine, invece di un bit; nelle coppie con le lettere scambiate
    le due sequenze differiscono proprio per lo scambio.
- **Per localizzare il guasto** (facoltativo, prima o dopo): una sonda lineare dell'identità della lettera sulle feature
  congelate di SigLIP2 attorno alle etichette direbbe se l'encoder la trasporta.

### 13.2 Piano del confronto F1 da zero, AdamW contro NorMuon (proposta, non avviata)

**Ricetta dati, una sola per i due rami** (una epoca, seme 0, batch 16, ordine registrato nel manifest dei dati):

| Componente | Origine | Esempi | Quota |
| --- | --- | ---: | ---: |
| Mix F1 ampio, 31 compiti, una domanda per scena | selezione del job 31948 (`data/f1/proiettore-1`) | 49.276 | 85,4% |
| Coppie del pilota: quadrant, coords, intersections | job 31880 (1.800 coppie) | 3.600 | 6,2% |
| Coppie con le lettere scambiate, domande originali | job 31978 (600 coppie) | 1.200 | 2,1% |
| Elenco delle etichette da sinistra a destra (nuovo) | stesse immagini: le 1.200 delle coppie con le lettere e 2.400 scene coord del mix ampio | 3.600 | 6,2% |
| **Totale** | | **57.676** | 3.605 passi (l'ultimo da 12) |

- Tutte le immagini esistono già: le 3.600 dell'elenco si vedono due volte nell'epoca, con la domanda originale e con
  l'elenco (14.253 scene coord nel mix ampio, fra cui scegliere le 2.400 che rispettano la distanza delle ascisse). Il
  solo elemento nuovo è la domanda dell'elenco, con generatore, controllo e
  correttore da scrivere e collaudare su CPU. Se Davide preferisce non introdurre supervisione nuova nel confronto degli
  ottimizzatori, si toglie quella riga (54.076 esempi, 3.380 passi), ma con questa diagnosi le lettere resterebbero
  probabilmente al caso in entrambi i rami.
- **Pesi iniziali comuni:** un job CPU costruisce il modello come `modello_reale` (seme 0) e salva l'adapter:
  proiettore con l'inizializzazione di `nn.Linear`, delimitatori dalle righe di `<|vision_start|>` e `<|vision_end|>` di
  Violetto, come nel 31949. Lo sha256 di `vl_adapter.safetensors` va in `inizializzazione` delle due config
  (`limite-vl-f1/2`, `--parti-da`); il trainer verifica all'avvio che l'impronta dei tensori addestrabili sia quella
  del file. SigLIP2 e Violetto restano preaddestrati e congelati.
- **Impostazioni comuni:** riscaldamento di 100 passi e coseno fino a 0 alla fine, come nel 31949; AdamW con lr
  massimo 10⁻³, betas (0,9; 0,95), eps 10⁻⁸, weight decay 0, clipping globale 1. Ramo A: AdamW su tutti i cinque
  tensori. Ramo B: NorMuon su `fc1.weight` e `fc2.weight` (μ 0,95, β₂ 0,9, weight decay 0), AdamW su bias e delimitatori.
  Checkpoint ogni 500 passi.
- **Learning rate di NorMuon, solo sui minibatch iniziali di training:** il valore 0,014 non si trasferisce, perché è
  stato calibrato su pesi già addestrati: ‖W‖_F di fc1 è 114,3 al passo 3080 (misurato nel 31979) contro circa 29
  attesi dall'inizializzazione di `nn.Linear` (√(2560/3)); fc2 60,6 contro circa 21 (√(1280/3)). Un job GPU di
  calibrazione, dalla stessa copia dei pesi casuali e sugli stessi primi lotti della schedula vera:
  1. AdamW per 150 passi;
  2. NorMuon per 150 passi a η₀ = 0,014;
  3. η* = η₀ × media geometrica su fc1 e fc2 del rapporto fra le mediane di ‖ΔW‖/‖W‖ di AdamW e di NorMuon ai passi
     100-149, cioè subito dopo il riscaldamento: la stessa regola che nel 31979 ha portato 0,012 a 0,014;
  4. se il fattore η*/η₀ esce da [0,5; 2], altri 150 passi di NorMuon a η* confermano che il rapporto torna vicino a 1.

  Le misure usano solo lotti di training; il rapporto ‖ΔW‖/‖W‖ si registra poi in tutti i passi dei due run, come
  controllo descrittivo della deriva.
- **Costo sulla stessa GPU fisica:** SLURM non permette di scegliere la scheda, quindi il costo per passo si misura nello
  stesso job della calibrazione, alternando blocchi di 25 passi dei due rami dallo stesso stato (tre blocchi per
  ramo). I due run registrano il bus della GPU; i tempi fra job diversi restano descrittivi.
- **Valutazioni:** al passo 500 la lettura intermedia, descrittiva e senza arresto: `f1-sviluppo-campione` (620),
  `pilota-sviluppo` (900), `lettere-sviluppo` (180) e un pacchetto nuovo dell'elenco sullo sviluppo (le 180 immagini
  delle coppie di sviluppo delle lettere). Le stesse al passo 2.000. Alla fine `f1-addestramento-campione`, `f1-sviluppo`
  (2.608), `pilota-sviluppo`, `lettere-sviluppo` ed elenco. Le scambiate si ricavano su CPU.
- **Scelta a fine F1:** criterio da registrare prima dei run, sul modello del §12.5: primario sulla media delle coppie del
  pilota con margine di 5 punti, tenuta sullo sviluppo v4 sopra −3 punti, costo misurato sulla stessa GPU al più 1,10
  volte; lettere ed elenco descrittivi.
- **Costo stimato** dalle misure su Lagrange (1,065 s per passo sulla scheda `01` nel 31949, 1,067 sulla `21` nel
  31981, fino al 20% in più sulla `C1`; 0,12-0,17 s per predizione):
  - calibrazione e costo: circa 25 minuti (450-600 passi più i caricamenti);
  - ciascun run: training 3.605 × 1,07 s ≈ 64 min (fino a circa 77 sulla scheda lenta); valutazioni circa 5 min ai
    passi 500 e 2.000 (1.900 predizioni) e 9,5 min alla fine (4.054 predizioni); caricamenti circa 2 min; in tutto
    circa 85 min (fino a 100);
  - in tutto 3,3-3,8 ore GPU, più la preparazione CPU dei dati (circa 20 minuti).
- **Da scrivere prima dei run:**
  - domanda dell'elenco con controllo, correttore e test;
  - preparazione del mix sullo schema di `scripts/f1_continuazione.py`;
  - job dei pesi iniziali;
  - job di calibrazione e costo, adattando `scripts/f1_continuazione_collaudo.py`;
  - punteggio, riusando `scripts/f1_continuazione_punteggio.py`.

  I training completi partono dopo che Davide avrà scelto la ricetta.

## 14. Confronto F1 da zero, AdamW contro NorMuon (via libera di Davide del 2026-12-02)

**Decisione.** Davide approva il piano del §13.2 (commit `7d0fc4a`) con due correzioni: l'elenco usa coppie intere idonee
e completa la quota con scene idonee del mix ampio; per l'elenco si misurano sia le lettere riconosciute sia la sequenza
esatta. Davide autorizza la preparazione, la calibrazione e i due training, poi il punteggio CPU con dipendenza afterok
dai due run. Il riservato resta chiuso.

### 14.1 Elenco delle etichette (`src/limite_vl/elenco.py`)

- **Domanda e gold:** «List the labels of the points from left to right.», con risposta le lettere dei punti per ascissa
  crescente, separate da virgola e spazio («B, D, K»), calcolate dalle sole coordinate della specifica.
- **Idoneità:** almeno due punti, ogni coppia di ascisse distante almeno 2 unità. Sulle specifiche v4 circa il 42% delle
  scene coord è idoneo (81% con 2 punti, 9% con 5): l'elenco pende verso le scene con pochi punti, e i conteggi effettivi
  per numero di punti sono nel manifest.
- **Verifica sulle scene reali**, per ogni immagine usata:
  - la specifica viene dal file delle coppie, oppure dalla chiave della scena (generatore v4, famiglia coord
    dell'indice);
  - il disegno della specifica coincide con l'immagine del mix, per byte o per pixel RGB;
  - sul disegno, l'ordine dei centri dei marcatori è uguale al gold e la distanza minima fra ascisse consecutive è
    almeno 2 − 0,25 unità;
  - ogni lettera è legata al proprio marcatore e i testi hanno lo stesso ordine dei marcatori.
- **Correttore** (`coord/elenco` in `f1_correttore`): considera le lettere maiuscole isolate nell'ordine della risposta
  finale. L'esito è corretto solo per la sequenza esatta. Per ogni immagine registra anche lettere attese, trovate e in
  più, ripetizioni e insieme esatto. Il compito sta nelle tabelle di `f1_mix` senza entrare nelle quote della selezione
  del 31948.

### 14.2 Ricetta (`scripts/f1_zero.py prepara`, una sola per i due rami)

| Componente | Origine | Esempi |
| --- | --- | ---: |
| Mix F1 ampio, 31 compiti, una domanda per scena | selezione del job 31948 | 49.276 |
| Coppie del pilota (quadrant, coords, intersections) | job 31880, 1.800 coppie | 3.600 |
| Coppie con le lettere scambiate, domande originali | job 31978, 600 coppie | 1.200 |
| Elenco: coppie con le lettere intere e idonee, poi scene coord idonee del mix ampio fino alla quota | stesse immagini | 3.600 |
| **Totale** (una epoca, seme 0, batch 16) | | **57.676**, 3.605 passi (l'ultimo da 12) |

- **Sviluppo dell'elenco** (`elenco-sviluppo`, ID opachi): le coppie di sviluppo delle lettere intere e idonee, più fino
  a 150 scene coord idonee dello sviluppo v4. Si escludono le scene con l'istanza di una scena di training (coord del mix
  ampio, coppie con le lettere, pilota): i gruppi del manifest includono le lettere, l'istanza no.
- **Separazione:** nessun PNG del mix nello sviluppo e nel riservato del pilota, nello sviluppo delle lettere, nello
  sviluppo F1 o nello sviluppo dell'elenco.
- **Pesi iniziali** (`scripts/f1_zero.py inizializza`): proiettore e delimitatori come nel trainer (seme 0), salvati una
  volta in `outputs/f1-zero-1/iniziale`, in sola lettura. Lo sha256 va nelle due config; il trainer lo verifica all'avvio
  (`--parti-da`) e al passo 0 confronta l'impronta dei tensori.
- **Impostazioni comuni:**
  - AdamW con lr 10⁻³, betas (0,9; 0,95), eps 10⁻⁸, weight decay 0, clipping globale 1;
  - riscaldamento di 100 passi e coseno fino alla fine; checkpoint ogni 500 passi;
  - predizioni ai passi 500 e 2.000 (`f1-sviluppo-campione`, `pilota-sviluppo`, `lettere-sviluppo`, `elenco-sviluppo`)
    e alla fine (in più `f1-addestramento-campione` e `f1-sviluppo` completo).
  - Ramo B: NorMuon su `fc1.weight` e `fc2.weight` (μ 0,95, β₂ 0,9, weight decay 0).

### 14.3 Calibrazione e criterio (registrati prima della calibrazione e dei run)

- **Calibrazione** (`scripts/f1_zero_calibrazione.py`, un job H100, solo lotti di training, dalla copia unica dei pesi
  casuali):
  1. AdamW e NorMuon a 0,014 per 150 passi;
  2. η₁ = 0,014 × la media geometrica su fc1 e fc2 del rapporto fra le mediane di ‖ΔW‖/‖W‖ dei due rami ai passi
     100-149, con due cifre;
  3. se il fattore esce da [0,5; 2], 150 passi di conferma a η₁: si tiene η₁ se il nuovo rapporto sta in [0,8; 1,25],
     altrimenti si applica una seconda correzione, segnalata, senza altra conferma;
  4. il costo si misura sulla stessa GPU, con tre blocchi alternati di 25 passi per ramo dai pesi iniziali, la mediana
     dei secondi per passo senza i primi 5 di ogni blocco e il rapporto NorMuon/AdamW.
- **Criterio** (`scripts/f1_zero_punteggio.py`, `CRITERIO`), a fine F1:
  - primario: media dei tre compiti del pilota delle coppie corrette, NorMuon − AdamW, margine 5 punti con IC95 sopra 0;
  - tenuta: media dei 31 compiti v4 sullo sviluppo completo, limite inferiore dell'IC95 sopra −3 punti;
  - costo: rapporto della calibrazione al più 1,10;
  - altrimenti si resta su AdamW;
  - la lettura al passo 500 (e 2.000), lettere, elenco, compiti uno per uno e tempi dei run restano descrittivi.
- **Validità:** tentativi completati, ID completi, config uguali salvo l'ottimizzatore, stessa sequenza, passo finale
  uguale a quello del manifest dei dati, pesi iniziali verificati al passo 0 in entrambi i run, calibrazione conforme
  con lo stesso lr della config NorMuon.
- **Limite:** un solo seme per ramo.

### 14.4 Preparazione e calibrazione (job 31988 CPU, 31989 GPU)

- **Preparazione** (job 31988, commit `68065bc`, conforme; `rapporti/f1-zero-preparazione-31988/`):
  - **mix:** 57.676 esempi e 3.605 passi, l'ultimo da 12, con 54.076 immagini distinte; le 3.600 dell'elenco si vedono
    due volte. Per origine: mix F1 49.276 (85,4%), pilota 3.600, lettere 1.200, elenco sulle lettere 366, elenco sul
    mix ampio 3.234;
  - **elenco sulle lettere:** 183 coppie su 600 intere e idonee (60 quadrant, 66 pair_lr, 57 pair_ud); le altre 417 non
    sono idonee;
  - **elenco sul mix ampio:** 3.234 scene accettate su 7.665 esaminate in ordine di seme; le 4.431 scartate non sono
    idonee;
  - **sulle specifiche** sono idonee 5.937 scene coord su 14.253: 2.934/3.578 con 2 punti, 1.872/3.547 con 3, 833/3.557
    con 4, 298/3.571 con 5;
  - **verifica sulle scene reali:** tutte le 3.600 immagini dell'elenco coincidono byte per byte col disegno della
    specifica; ordine dei marcatori, legame e ordine dei testi sono giusti dappertutto; la distanza minima è 1,998 unità;
  - **numero di punti nell'elenco di training:** 1.661 con 2, 1.144 con 3, 580 con 4, 215 con 5. La prima lettera del
    gold va da 149 a 203 casi per ciascuna delle 20 lettere;
  - **sviluppo dell'elenco:** 214 immagini, cioè 32 coppie delle lettere intere (64 immagini; 58 coppie non idonee) e
    150 scene dello sviluppo v4 (su 459 esaminate: 263 non idonee, 46 con l'istanza di una scena di training). Per
    numero di punti: 76 con 2, 89 con 3, 34 con 4, 15 con 5;
  - **separazione** completa: 0 in ogni intersezione. Ordine `af9469b0…`, riletto uguale.
- **Pesi iniziali** (`outputs/f1-zero-1/iniziale`, in sola lettura): sha256 `80712d02…`, impronta dei tensori `8874f075…`,
  uguale a quella del modello. Norme di Frobenius: fc1 29,20, fc2 20,65, delimitatori 59,43; i delimitatori sono le righe
  di Violetto.
- **Calibrazione** (job 31989, H100 bus `01`, conforme; `rapporti/f1-zero-calibrazione-31989/`):
  - **mediane di ‖ΔW‖/‖W‖** ai passi 100-149: AdamW 0,0163 su fc1 e 0,0149 su fc2; NorMuon a 0,014 0,0181 e 0,0190;
  - **learning rate:** fattore 0,839 (in banda), quindi **η = 0,012** per NorMuon, senza conferma;
  - **costo** a blocchi alternati: 1,060 s per passo AdamW e 1,064 NorMuon, rapporto 1,004; ottimizzatore 1,1 e 4,7 ms;
    picco di memoria 40,1 GiB;
  - **controlli:** pesi iniziali uguali al file, encoder e Violetto identici e stessa sequenza in tutti i segmenti;
  - **loss dopo 150 passi:** 11,32 → 1,12 con AdamW, 11,32 → 1,22 con NorMuon a 0,014.
- **Config:** `config/runs/f1-zero-1-adamw.json` e `-normuon.json`, che differiscono solo nell'ottimizzatore.
- **Ordine dei run**, estratto con sha256 di `f1-zero-1/ordine-dei-run`: prima AdamW, poi NorMuon (`afterany`); il
  punteggio CPU parte con `afterok` da entrambi.

### 14.5 Esito dei due run (job 31991 AdamW, 31992 NorMuon, punteggio 31993)

- **Run:** entrambi `COMPLETED 0:0` al primo tentativo, sulla stessa H100 (bus `01`). AdamW ha impiegato 1 h 25 min
  (11:37–13:02), NorMuon 1 h 26 min (13:02–14:28). I tempi per passo nei run sono 1,064 e 1,067 s, con picco di memoria
  40,9 e 40,8 GiB.
- **Validità:** tutti i controlli del §14.3 sono superati. In particolare la config differisce solo nell'ottimizzatore,
  la sequenza delle scene è la stessa, il passo finale 3.605 coincide coi dati e i pesi iniziali sono verificati al
  passo 0 in entrambi i run. Predizioni, checkpoint e registri sono su Lagrange in `outputs/f1-zero-1/`; la copia
  leggera è in `rapporti/f1-zero-run-31991-31992/`.

| Fine F1 (passo 3.605) | NorMuon | AdamW | NorMuon − AdamW [IC95] |
| --- | ---: | ---: | ---: |
| Coppie quadrant (150) | 24,0% | 15,3% | +8,7 [+1,5; +15,9] |
| Coppie coords (150) | 0,0% | 0,0% | 0,0 |
| Coppie intersections (150) | 83,3% | 44,0% | +39,3 [+30,2; +47,4] |
| **Primario, media delle coppie del pilota** | 35,8% | 19,8% | **+16,0 [+12,1; +19,7]** |
| **Tenuta, sviluppo v4 (31 compiti)** | 78,7% | 70,3% | **+8,4 [+6,5; +10,4]** |
| Elenco, sequenze esatte (214) | 186 | 188 | −0,9 [−4,6; +2,7] |
| Elenco, lettere trovate / insiemi esatti | 99,2% / 208 | 98,7% / 205 | |
| Coppie con le lettere scambiate (90) | 3 | 2 | |
| Costo (calibrazione, stessa GPU) | 1,004 × AdamW | | |

- **Decisione secondo il criterio registrato: NorMuon.** Il primario supera il margine di 5 punti con l'IC95 sopra 0, la
  tenuta passa (limite inferiore +6,5 punti) e il costo anche (1,004).
- **Lettura intermedia** (descrittiva):
  - **passo 500:** il primario è 0/1,3/19,3% per NorMuon contro 0/0/1,3% per AdamW (quadrant/coords/intersections);
    sviluppo v4 sul campione 54,8% contro 42,6%; elenco 81 contro 12 sequenze esatte;
  - **passo 2.000:** intersections 74,0% contro 22,7%, sviluppo v4 sul campione 74,8% contro 62,4%, elenco 163 contro
    149.
- **Rispetto al run 31949** (solo mix ampio, AdamW, passo 3080, contesto): sviluppo v4 62,3%, intersections 10,7%,
  quadrant 4,0%. Anche il ramo AdamW con la nuova ricetta è più alto (70,3%, 44,0%, 15,3%), ma il confronto mescola
  ricetta e durata.
- **Compiti v4 con la differenza maggiore** (NorMuon − AdamW, in punti di accuratezza sulle scene):
  - a favore di NorMuon: polygon/highest +77 (38/39 contro 8/39), right_vertex +29, lowest +26, function/vertex_ud +25,
    intersections +21, polygon/rightmost +21;
  - a favore di AdamW: coord/side_y −8, coord/exists −3, coord/coords −3, polygon/m_side −3.
- **Elenco e lettere:**
  - **l'elenco si impara in entrambi i rami:** 87–88% di sequenze esatte e 99% delle lettere trovate. Sulle coppie delle
    lettere idonee, 26–27 coppie su 32 hanno entrambe le sequenze esatte;
  - **le risposte dipendono dal numero di punti:** con 2 punti sono esatte 71–74 su 76, con 5 punti 6–7 su 15;
  - **le domande sulle lettere non migliorano:** le coppie con le lettere scambiate restano 0–2 su 30 per compito.
    AdamW non risponde più sempre `right` (30 `left`, 30 `right`), ma la risposta non segue lo scambio. Anche «c'è un
    punto con l'etichetta X?» resta al caso (coord/exists 28/59 e 26/59);
  - **lettura:** riconoscere le lettere e il loro ordine (elenco) non basta a rispondere sulle relazioni fra punti
    nominati. Il controllo non dice se il limite sia nel proiettore o nel decoder congelato.
- **Limiti:**
  - un solo seme per ramo; il learning rate di NorMuon è calibrato sui primi 150 passi;
  - a fine run le norme di fc2 divergono (84,3 contro 64,9; fc1 123,1 contro 121,4);
  - lo sviluppo dell'elenco pende verso le scene con pochi punti.

## 15. Confronto F1 fra livelli di SigLIP2: ultimo, penultimo e terzultimo blocco (via libera di Davide del 2026-12-02; concluso il 2026-12-03: blocco 24)

**Decisione.** Davide chiede di scegliere quale uscita di SigLIP2 SO400M NaFlex alimenta il proiettore principale di
Violetto. Encoder e Violetto restano congelati e ogni run parte da un proiettore nuovo; la continuazione dal passo 3080 è
un esperimento concluso. Davide autorizza i collaudi necessari, i training GPU e il punteggio CPU, da inviare con
dipendenze SLURM dopo il collaudo. Il riservato resta chiuso.

**Rami (Davide, 2026-12-02, prima di ogni invio).** Il confronto era stato preparato fra ultimo e penultimo blocco. Davide
ha poi spostato B sul terzultimo e infine ha chiesto tre rami: A sul blocco 26, B sul 25 e C sul 24. A è il riferimento
della regola. Nessun job era partito.

**Fase successiva**, già decisa e da implementare dopo la lettura dei tre rami: blocchi 8, 16 e 24 fusi all'ingresso
oppure reiniettati dopo i primi tre blocchi del decoder, con tre rami 4608 → 1280 → 1280. Posizione 2D aggiuntiva e value
embeddings visivi sono rinviati.

### 15.1 Rami e codice

| Ramo | Nome | `vision_feature_block` | Uscita di SigLIP2 (indici da zero) | Ingresso del proiettore |
| --- | --- | ---: | --- | --- |
| A | `ultimo` | 26 | blocco 26, il `last_hidden_state` attuale | `post_layernorm(hidden_states[27])` |
| B | `penultimo` | 25 | blocco 25 | `post_layernorm(hidden_states[26])` |
| C | `terzultimo` | 24 | blocco 24 (anche il più profondo della fase successiva) | `post_layernorm(hidden_states[25])` |

- **In comune:** la stessa `post_layernorm` congelata, applicata una volta; LayerNorm per patch senza parametri, 2×2, MLP
  4608 → 2560 → 1280; encoder in FP32, Violetto in BF16.
- **Implementazione** (`VLConfig.vision_feature_block` in `modeling.py`):
  - durante la chiamata a SigLIP2, `encoder.layers` contiene solo i blocchi 0..k, poi torna intero;
  - l'encoder esegue i blocchi in ordine e applica la `post_layernorm`: B non calcola il blocco 26, C non calcola il 25
    e il 26;
  - i pesi dell'encoder e l'impronta dei congelati restano gli stessi nei tre rami;
  - con `None` o con l'ultimo indice il percorso è quello storico.
- **Configurazione e ricarica:**
  - il formato `limite-vl-f1/3` del trainer aggiunge `vision_feature_block` (solo SigLIP2, da 0 a 26);
  - il modello si costruisce col blocco della config in training, in ripresa e in `predici`;
  - i checkpoint scrivono il blocco in `vl_config.json` e `load_adapter` rifiuta un checkpoint di un altro blocco (un
    adapter senza il campo vale come ultimo blocco);
  - i pesi iniziali comuni, col blocco nullo, si caricano con `--parti-da` senza quel controllo, dopo sha256 e
    `vl_config`.
- **Test CPU** (`tests/test_f1_livello.py`), con un Siglip2VisionModel piccolo vero:
  - percorso uguale bit per bit a `modeling.py` del commit `dbd1571` con `None` e con l'ultimo indice;
  - con k < ultimo, ingresso del proiettore uguale a `post_layernorm(hidden_states[k + 1])`, blocchi successivi non
    eseguiti ed encoder di nuovo intero, anche dopo un forward interrotto;
  - token immagine, ricarica, formato F1/3, delimitatori, regola, test esatto e punteggio di punta a punta;
  - collaudo finto: inizializzazione e collaudo interi su CPU con un encoder piccolo di 27 blocchi (26, 25 e 24 come
    nei run), un decoder finto con generazione e i dati finti: conformi.

### 15.2 Variabile isolata: dati, ricetta e pesi iniziali

- **Dati:** il mix del §14.2 (`data/f1/zero-1`), 57.676 esposizioni nello stesso ordine (seme 0, una epoca, batch 16,
  3.605 passi). Il trainer verifica il flusso registrato.
- **Ricetta:** quella del run 31992 (§14.2 e §14.4). NorMuon con lr 0,012 su `fc1.weight` e `fc2.weight`, AdamW con lr
  10⁻³ su bias e delimitatori, riscaldamento di 100 passi e coseno, clipping 1, checkpoint ogni 500 passi, predizioni ai
  passi 500 e 2.000 e alla fine.
- **Config:** `config/runs/f1-livello-1-ultimo.json`, `-penultimo.json` e `-terzultimo.json` differiscono solo in
  `vision_feature_block` (26, 25 e 24). Rispetto alla config del 31992 cambiano formato, pesi iniziali e blocco.
- **Pesi iniziali** (`scripts/f1_livello.py inizializza`, una copia in sola lettura in `outputs/f1-livello-1/iniziale`):
  - **proiettore:** lo stesso percorso del job 31988 (modello del trainer su CPU, seme 0, config del 31988). È atteso
    uguale al proiettore iniziale del 31992; il confronto è informativo;
  - **delimitatori estratti a caso:** N(0, σ²) in float32 da un generatore CPU dedicato col seme 1, con σ la radice della
    media dei quadrati delle due righe originali di Violetto. Hanno quindi la scala dei delimitatori del 31992 e direzioni
    casuali;
  - **correzione:** nel job 31988 i delimitatori erano le righe di Violetto, benché la config li dicesse casuali (record
    del 31988). Il nuovo record verifica sui tensori sia i delimitatori estratti sia quelli del file del 31988;
  - **record:** seme, σ (anche in esadecimale float32), RMS della tabella degli embedding, coseni con le righe di
    Violetto, sha256 e impronta dei tensori. Lo sha256 va nelle tre config.
- **Ordine dei run**, registrato prima: i rami in ordine crescente di sha256(`f1-livello-1/ordine-dei-run/<ramo>`), cioè
  **C, poi A, poi B**. Ogni run parte dopo il precedente (`afterany`); il punteggio CPU parte con `afterok` dai tre.

### 15.3 Collaudo GPU (`scripts/f1_livello.py collaudo`, prima dei run)

Su tre lotti reali del mix (passi 0, 1.802 e 3.604), in training e in valutazione, con uguaglianza esatta in ogni
confronto:
1. config uguali salvo il blocco; pesi iniziali e mix registrati (sha256 del manifest, dei file e del flusso, 57.676
   esposizioni, 3.605 passi);
2. A uguale bit per bit a `modeling.py` del commit `dbd1571` a parità di pesi: ingressi dell'encoder, feature, embedding
   del decoder, stati finali e loss; stessa generazione su 8 immagini dello sviluppo del pilota;
3. B esegue i blocchi 0..25 e C i blocchi 0..24 in ogni gruppo, nessun altro. L'ingresso del proiettore di B è uguale
   a `post_layernorm(hidden_states[26])` dell'encoder intero e quello di C a `post_layernorm(hidden_states[25])`, e
   ciascuno all'uscita catturata del proprio blocco dopo la stessa norm. A legge `post_layernorm(hidden_states[27])`.
   Le feature dei tre rami sono diverse fra loro;
4. token immagine: stessi gruppi e stessi ingressi dell'encoder (pixel, maschera, griglie) nei tre rami, feature pari ai
   token `<|image_pad|>` di ogni riga, embedding del decoder diversi da quelli di A solo nelle posizioni immagine,
   delimitatori dei pesi iniziali;
5. adapter dei tre rami uguali fra loro e al file, delimitatori diversi dalle righe di Violetto; encoder e Violetto
   identici nei tre rami e nel riferimento;
6. ricarica: i checkpoint registrano il blocco e i caricamenti con un blocco diverso falliscono; i checkpoint di B e C
   ricaricati con la loro config danno le stesse feature;
7. tre passi del trainer per ramo, nell'ordine dei run: esito ok, congelati invariati, impronta iniziale uguale a quella
   del file, checkpoint col blocco giusto, loss finite;
8. costo sulla stessa GPU, descrittivo: forward e backward dei tre rami sui lotti del collaudo, tre blocchi alternati di
   10 passi nell'ordine dei run, mediana dei secondi per passo senza i primi 2 di ogni blocco, rapporto con A e memoria
   del passo.

Un controllo fallito ferma l'invio dei run.

### 15.4 Criterio di scelta (registrato prima dei run; `scripts/f1_livello_punteggio.py`, `CRITERIO`)

- **Riferimento:** A, il blocco 26. B e C si confrontano ciascuno con A sulle stesse coppie.
- **Stimando primario**, per X = B e X = C: Δ_X è la media sui tre compiti del pilota (quadrant, coords,
  intersections) della quota di coppie di sviluppo con entrambe le risposte corrette, X − A, a fine F1 (passo 3.605).
  L'unità è la coppia: 150 per compito, insiemi disgiunti, esito binario appaiato fra i rami.
- **Intervallo al 95%:**
  - per compito, la differenza appaiata di Newcombe (1998, metodo 10): intervalli di Wilson combinati con la correlazione
    φ dei due esiti, definita anche senza successi, come atteso per coords;
  - per la media, MOVER (Zou e Donner 2008), perché i compiti sono indipendenti;
  - è lo stesso metodo dei §12 e §14.
- **Tenuta**, per X = B e X = C: media dei 31 compiti v4 sullo sviluppo F1 completo (2.608 scene). Il limite inferiore
  dell'IC95 di X − A deve stare sopra −3 punti.
- **Candidato:** un ramo con Δ_X ≥ +3 punti, IC95 sopra 0 e tenuta superata.
- **Regola:**
  - **nessun candidato:** A resta il riferimento operativo. Per ogni ramo si riporta l'esito: «A migliore» se l'IC95 di
    Δ_X sta sotto 0, «non supera la tenuta», «inconcludente» negli altri casi (anche un vantaggio con IC95 sopra 0 ma
    sotto 3 punti);
  - **un candidato:** si sceglie quello;
  - **due candidati:** si sceglie quello con Δ_X maggiore, calcolato in forma esatta dalle coppie discordanti; a parità,
    quello con la tenuta maggiore, poi B. Se l'IC95 di C − B comprende 0, la scelta si dichiara «per stima puntuale».
- **Molteplicità:**
  - i confronti con A sono due, ciascuno al 95%. La probabilità di lasciare A quando nessun livello è migliore è quindi
    nominalmente al più 5% (Bonferroni su due limiti unilaterali al 2,5%), contro il 2,5% di un confronto solo;
  - il margine di 3 punti riduce ancora quel rischio;
  - come sensibilità si riportano gli intervalli simultanei di Bonferroni (97,5% ciascuno, z = 2,2414).
- **Perché 3 punti e non 5:**
  - il costo è quasi lo stesso (B e C saltano 1 e 2 blocchi dell'encoder su 27), quindi il margine non deve compensare
    un costo come nei §12 e §14;
  - resta una soglia minima per due motivi. Con un solo seme per ramo l'intervallo non include la variabilità fra semi né
    il non determinismo della GPU. Inoltre il riferimento operativo per la fase dei blocchi 8, 16 e 24 cambia solo per un
    guadagno non trascurabile;
  - con la discordanza del 31993 la semiampiezza dell'IC95 era circa 3,8 punti. La differenza minima rilevabile è quindi
    dell'ordine di 4 punti per confronto: la soglia di 3 punti pesa solo se le serie discordano poco.
- **Sensibilità, senza peso nella regola:** per B − A, C − A e C − B, il test esatto di randomizzazione stratificato per
  compito e McNemar esatto per compito. Sotto H0 ogni coppia discordante favorisce l'uno o l'altro ramo con probabilità
  1/2; il p bilaterale della media è condizionato alle coppie discordanti.
- **Nel rapporto:**
  - le differenze appaiate B − A (25 contro 26) e C − A (24 contro 26), con IC95, intervallo simultaneo e compiti uno
    per uno;
  - il confronto diretto C − B (24 contro 25), per compito, con IC95 e tenuta, descrittivo;
  - coppie con le lettere scambiate, elenco (sequenze esatte, lettere trovate), letture ai passi 500 e 2.000;
  - il costo misurato: secondi per passo e memoria dei tre rami sulla stessa GPU (collaudo), e per ogni run secondi per
    passo, durata, picco di memoria e GPU, senza criterio di costo;
  - A rispetto al 31992, da cui differisce nei delimitatori e nel non determinismo della GPU.
- **Validità** (senza, nessuna decisione):
  - tentativi completati e ID completi nei pacchetti prescritti, per i tre run;
  - config uguali salvo `vision_feature_block` (26, 25 e 24) e lo stesso blocco nel `vl_config.json` del checkpoint
    finale;
  - stessa sequenza di scene e passo finale uguale ai dati;
  - pesi iniziali verificati al passo 0 in tutti i run, con lo stesso sha256;
  - collaudo conforme sulle stesse config e sugli stessi pesi iniziali, e stesso commit del collaudo nei tre run.
- **Solo sviluppo:** la decisione usa solo lo sviluppo; il riservato resta chiuso.
- **Limiti del disegno:**
  - un solo seme per ramo: l'inferenza riguarda questi tre modelli. Le 150 coppie per compito non sono repliche
    dell'addestramento, quindi l'intervallo non dice quanto il risultato si ripeterebbe con un altro seme;
  - il learning rate di NorMuon è stato calibrato sull'ultimo livello (§14.4) e si applica anche a B e C: se favorisce un
    ramo, favorisce A;
  - l'ordine dei run è fissato prima; le GPU assegnate possono differire, quindi i tempi dei run restano descrittivi e il
    costo si confronta sulla misura del collaudo.

### 15.5 Invio e durata

- **Job:** preparazione CPU (test e pesi iniziali), collaudo GPU (al più 1 h), i tre run GPU in sequenza (circa 1 h 25 min
  ciascuno sulla H100 del 31992, limite di 3 h) e il punteggio CPU.
- **Dipendenze**, inviate solo dopo il collaudo conforme e sullo stesso commit: C, poi A con `afterany` da C, poi B con
  `afterany` da A; il punteggio con `afterok` dai tre. Durante i run il cluster non si aggiorna.

### 15.6 Preparazione (job 32045 CPU, commit `75aa345`, conforme)

- **Test:** 9 file, 302 controlli superati e nessuno fallito; il collaudo finto a tre rami è conforme anche sul cluster.
- **Pesi iniziali** (`outputs/f1-livello-1/iniziale`, in sola lettura; `rapporti/f1-livello-preparazione-32045/`):
  - sha256 `5a0d619a…`, impronta dei tensori `2a74af53…`, uguale a quella del modello; `vl_config.json` col blocco
    nullo;
  - proiettore uguale bit per bit a quello del 31988 (norme di Frobenius fc1 29,20 e fc2 20,65);
  - delimitatori: σ = 1,1745 (`3f965711` in float32), l'RMS delle due righe di Violetto (1,1746 e 1,1745). Gli estratti
    hanno RMS 1,211 (1,224 e 1,198 per riga), norme 43,8 e 42,9 contro 42,0 delle righe, coseni con le righe 0,007 e
    −0,026, e si riproducono uguali da seme e scala;
  - correzione verificata sui tensori: i delimitatori del file del 31988 sono le righe di Violetto, i nuovi ne sono
    diversi.
- **Config:** lo sha256 è nelle tre config (`inizializzazione.adapter_sha256`).

### 15.7 Invio (2026-12-02, 23:29, commit `8042760`)

- **Collaudo GPU 32046**, inviato alle 23:13. È in coda per mancanza di GPU: le tre GPU di `lagrange0` sono occupate da
  job di altri utenti e SLURM ne stima l'avvio per il 3 dicembre alle 07:00.
- **Cambio di procedura, deciso da Davide prima dell'invio delle 23:29.** Il §15.5 prevedeva di inviare i run dopo aver letto il collaudo
  conforme. Davide ha scelto di inviare subito la catena, così i run non dipendono dalla VPN al mattino:
  - i run partono solo se il collaudo esce con codice 0, cioè conforme in tutti i controlli;
  - il collaudo si legge appena possibile e, se mostra risultati inattesi, i run si cancellano;
  - con `--kill-on-invalid-dep=yes`, un collaudo non conforme cancella da solo run e punteggio.

| Job | Ruolo | Dipendenze |
| --- | --- | --- |
| 32047 | run C, `terzultimo` (blocco 24) | `afterok:32046` |
| 32048 | run A, `ultimo` (blocco 26, riferimento) | `afterok:32046`, `afterany:32047` |
| 32049 | run B, `penultimo` (blocco 25) | `afterok:32046`, `afterany:32048` |
| 32050 | punteggio CPU (`collaudo-32046/collaudo.json`) | `afterok:32047:32048:32049` |

Ogni run dipende anche dal collaudo: se SLURM cancellasse un run dopo un collaudo non conforme, un `afterany` da solo
lascerebbe partire il successivo.

### 15.8 Esito (job 32046-32050; `rapporti/f1-livello-run-32047-32049/`)

#### Esito dei tre run (job 32047-32049, collaudo 32046, punteggio 32050)

- **Collaudo 32046** (23:58–00:04, 350 s): conforme, 22 controlli su 22.
  - Su tre lotti reali, in training e in valutazione, A è uguale bit per bit a `modeling.py` del commit `dbd1571`:
    differenza massima 0 su feature, embedding del decoder, stati finali e loss.
  - L'ingresso del proiettore di B è uguale a `post_layernorm(hidden_states[26])` e quello di C a
    `post_layernorm(hidden_states[25])`, con i soli blocchi 0..25 e 0..24 eseguiti. Dopo ogni forward l'encoder torna
    intero.
  - I token immagine coincidono nei tre rami (nel lotto 0, 4.495 token per 16 immagini); la generazione di A è uguale al
    riferimento.
  - La ricarica rispetta il blocco; tre passi del trainer per ramo sono conformi.
  - Lo stato «dirty» registrato viene solo dalle righe del ledger aggiunte dopo il commit (verifica sotto).
- **Run:** tutti `COMPLETED 0:0` al primo tentativo, sulla stessa H100 NVL del collaudo (`lagrange0`, uuid `55e37d33…`,
  bus 33), nell'ordine registrato:
  - C dalle 00:04 alle 01:26 (01:22:13);
  - A dalle 01:26 alle 02:53 (01:26:40);
  - B dalle 02:53 alle 04:17 (01:24:30).
- **Validità:** i 14 controlli del §15.4 sono superati:
  - tentativi completati e ID completi nei pacchetti prescritti;
  - config uguali salvo `vision_feature_block` (26, 25 e 24) e lo stesso blocco nel checkpoint finale;
  - stessa sequenza di scene (`af9469b0…`) e passo finale 3.605 uguale ai dati;
  - pesi iniziali `5a0d619a…` verificati al passo 0 nei tre run;
  - collaudo conforme sulle stesse config e stesso commit (`8042760`) del collaudo.
- **Codice eseguito, verificato sul Mac:** in tutti e cinque i job è il commit `8042760`. Lo sha256 del diff registrato
  da ciascun job coincide con quello delle sole righe del ledger presenti al suo avvio: 5 per il collaudo, 6, 7 e 8 per
  i run C, A e B, 9 per il punteggio.

| Fine F1 (passo 3.605) | A, 26 | B, 25 | C, 24 | B − A [IC95] | C − A [IC95] | C − B [IC95] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coppie quadrant (150) | 24,0% | 38,7% | 90,0% | +14,7 [+6,9; +22,2] | +66,0 [+56,5; +73,3] | +51,3 [+41,6; +59,6] |
| Coppie coords (150) | 0,7% | 0,7% | 3,3% | 0,0 [−3,1; +3,1] | +2,7 [−0,1; +6,7] | +2,7 [−0,9; +6,9] |
| Coppie intersections (150) | 80,0% | 85,3% | 87,3% | +5,3 [−0,8; +11,6] | +7,3 [+0,9; +14,0] | +2,0 [−2,5; +6,7] |
| **Primario, media delle coppie del pilota** | 34,9% | 41,6% | 60,2% | **+6,7 [+3,2; +10,1]** | **+25,3 [+21,4; +28,9]** | +18,7 [+14,9; +22,1] |
| **Tenuta, sviluppo v4 (31 compiti, 2.608 scene)** | 78,2% | 83,5% | 90,7% | +5,3 [+3,6; +7,0] | +12,5 [+10,8; +14,1] | +7,2 [+5,6; +8,8] |
| Coppie con le lettere scambiate (90) | 4 | 11 | 68 | | | |
| Elenco, sequenze esatte (214) | 190 | 186 | 194 | −1,9 [−6,4; +2,5] | +1,9 [−2,4; +6,2] | +3,7 [−0,8; +8,5] |
| Elenco, lettere trovate / insiemi esatti | 98,7% / 206 | 98,7% / 206 | 98,4% / 204 | | | |

#### Decisione secondo il criterio registrato: C (terzultimo, blocco 24)

- **B e C sono entrambi candidati** (Δ ≥ +3 punti, IC95 sopra 0, limite inferiore della tenuta sopra −3 punti):
  - B: +6,7 [+3,2; +10,1], tenuta [+3,6; +7,0];
  - C: +25,3 [+21,4; +28,9], tenuta [+10,8; +14,1].
- **Scelta:** fra due candidati vale la Δ maggiore, quindi C. L'IC95 di C − B, [+14,9; +22,1], esclude 0, quindi la
  scelta non è «per stima puntuale».
- **Sensibilità**, senza peso nella regola:
  - gli intervalli simultanei di Bonferroni (97,5% ciascuno) restano sopra 0: B − A [+2,7; +10,6], C − A
    [+20,7; +29,4];
  - randomizzazione esatta stratificata: p = 1,8·10⁻⁴ (B − A), 1,2·10⁻²⁵ (C − A), 2,9·10⁻¹⁸ (C − B);
  - McNemar per compito (coppie discordanti):

| Compito | B − A | C − A | C − B |
| --- | --- | --- | --- |
| quadrant | 30 contro 8, p = 4,7·10⁻⁴ | 103 contro 4, p = 6,6·10⁻²⁶ | 82 contro 5, p = 5,1·10⁻¹⁹ |
| intersections | 15 contro 7, p = 0,13 | 18 contro 7, p = 0,043 | 7 contro 4, p = 0,55 |
| coords | 1 contro 1, p = 1 | 4 contro 0, p = 0,13 | 5 contro 1, p = 0,22 |

#### Quando compare la differenza

- **Letture intermedie** (descrittive): fino al passo 2.000 i tre rami non si distinguono sul pilota.
  - **passo 500:** primario 5,1%, 7,3% e 9,3% (A, B, C); C − A +4,2 [+1,4; +7,3], B − A +2,2 [−0,3; +4,9];
  - **passo 2.000:** primario 31,1%, 32,7% e 31,6%; B − A +1,6 [−1,8; +4,9], C − A +0,4 [−3,0; +3,9];
  - **lettere scambiate:** al passo 2.000 sono 3, 6 e 4 su 90; quadrant 23,3%, 22,0% e 22,0%.
- **Loss di training.** Le scene sono le stesse e nello stesso ordine, quindi le finestre si confrontano a coppie.
  - Media della loss sui passi 0-1.999: 0,548 (A), 0,558 (B) e 0,555 (C). Fino al passo 2.400 C segue A.
  - Fra i passi 2.400 e 2.800 la loss di C scende: C − A passa da −0,03 a −0,09 in finestre di 50 passi.
  - Sui passi 3.000-3.599 la media è 0,219 (A), 0,195 (B) e 0,131 (C). B si stacca da A più lentamente.
- **Lettura:** C acquisisce una capacità in più fra i passi 2.400 e 2.800 circa. Non ci sono predizioni fra il passo
  2.000 e la fine, quindi il momento si ricava solo dalla loss.

#### Dove guadagna C

- **Sviluppo v4, compiti con le etichette** (C − A in punti di accuratezza sulle scene, al passo 3.605):

| Compito | A | B | C | C − A |
| --- | ---: | ---: | ---: | ---: |
| coord/quadrant | 48,6% | 64,9% | 97,3% | +48,6 |
| coord/side_y | 51,4% | 64,9% | 97,3% | +45,9 |
| shapes/exists | 54,2% | 89,8% | 99,2% | +44,9 |
| coord/exists | 57,6% | 64,4% | 96,6% | +39,0 |
| coord/pair_lr | 46,8% | 61,9% | 81,0% | +34,1 |
| polygon/exists | 62,3% | 82,0% | 95,1% | +32,8 |
| coord/side_x | 64,9% | 70,3% | 97,3% | +32,4 |
| coord/pair_ud | 53,2% | 54,8% | 83,3% | +30,2 |
| shapes/label_type | 70,3% | 85,4% | 99,5% | +29,2 |
| coord/coords | 5,6% | 14,3% | 23,0% | +17,5 |

  - Sono i compiti che i §11.8, §12 e §13 davano come non appresi: presenza delle etichette, relazioni fra punti
    nominati, lato degli assi, quadranti.
  - Gli altri 21 compiti differiscono di −0,8/+6,8 punti; 6 sono al 100% in tutti i rami.
  - Le perdite maggiori di C sono −0,8 punti, su polygon/side_len e shapes/count_type.
- **Pilota, quadrant:**
  - accuratezza per immagine 94,7% contro 46,7% (A) e 60,3% (B);
  - quota di coppie in cui la risposta cambia fra le due varianti: 96,7%, contro 48,0% e 63,3%. Al passo 2.000 era
    43-45% in tutti i rami.
- **Coppie con le lettere scambiate** (30 per compito):
  - C: pair_lr 22, pair_ud 18, quadrant 28;
  - A: 0, 2 e 2; B: 4, 3 e 4;
  - nei run precedenti erano 0-2 su 30 per compito (§12-§14).
- **Campione di training** (186 scene) **e sviluppo**, media dei compiti: A 88,2% e 78,2%, B 89,2% e 83,5%, C 92,5% e
  90,7%. Lo scarto di A è di 10 punti, quello di C di 1,8 (descrittivo, campione piccolo).
- **Coordinate:** restano il collo di bottiglia anche per C: 5 coppie su 150 (3,3%), 20,0% delle immagini, 23,0% su
  coord/coords.

#### Costo misurato (descrittivo, nessun criterio)

| | A, 26 | B, 25 | C, 24 |
| --- | ---: | ---: | ---: |
| Stessa GPU (collaudo), s per passo forward + backward, mediana | 0,973 | 0,949 (×0,975) | 0,915 (×0,941) |
| Stessa GPU, memoria del passo | 32,4 GiB | 32,4 GiB | 32,4 GiB |
| Run, s per passo (mediana) | 1,077 | 1,049 (×0,974) | 1,010 (×0,938) |
| Run, ore di training / picco di memoria | 1,44 h / 40,82 GiB | 1,40 h / 40,82 GiB | 1,37 h / 40,82 GiB |

- C costa circa il 6% in meno per passo, perché non esegue i blocchi 25 e 26.
- La memoria non cambia: l'encoder gira senza gradiente e il picco dipende dal decoder.
- I tre run e il collaudo sono sulla stessa GPU fisica, quindi anche i tempi dei run sono confrontabili.

#### A rispetto al run 31992 (contesto)

A differisce dal 31992 nei delimitatori iniziali, estratti invece che copiati da Violetto, e nel non determinismo della
GPU.
- Primario −0,9 [−3,7; +1,9], tenuta −0,5 [−2,1; +1,0].
- Quadrant 24,0% in entrambi; intersections 80,0% contro 83,3%; coords 0,7% contro 0,0%.
- Lettere scambiate 4 contro 3; elenco 190 contro 186.

La correzione dei delimitatori non cambia il riferimento entro gli intervalli.

#### Lettura

- **Il legame lettera-posizione si impara col blocco 24.** Con l'ultimo livello nessun run lo aveva imparato (§11.8,
  §12, §13). Col blocco 24 compare nello stesso budget di 3.605 passi e si generalizza alle geometrie nuove dello
  sviluppo.
- **L'effetto cresce scendendo da 26 a 24**, almeno su questi tre livelli: B ne ottiene una parte (quadrant 38,7%,
  lettere 11 su 90, loss sotto A di 0,02).
- **Spiegazione possibile, non verificata qui.** Gli ultimi blocchi di SigLIP2, addestrati per l'allineamento globale
  fra immagine e testo, mescolano l'informazione locale che serve per legare una lettera alla sua posizione.
- **Il learning rate non spiega il risultato.** È stato calibrato sull'ultimo livello (§14.4): se favorisce un ramo,
  favorisce A.
- **Con un seme per ramo** la conclusione riguarda questi tre modelli con questo budget. Non dice se A o B imparerebbero
  il legame con più passi o con un altro seme: la transizione di C è tardiva e il suo momento può variare.

#### Limiti

- Un solo seme per ramo; le 150 coppie per compito non sono repliche dell'addestramento.
- Nessuna predizione fra il passo 2.000 e la fine: il momento della transizione si ricava solo dalla loss.
- Solo sviluppo; il riservato resta chiuso.
- Il pilota misura la generalizzazione a geometrie nuove dello stesso generatore: la conferma su grafici indipendenti
  resta da fare.

#### Proposte per Davide (da decidere)

1. **Riferimento operativo.** Per la regola registrata il blocco 24 diventa il riferimento per il proiettore principale
   di Limite-VL.
2. **Fase dei blocchi 8, 16 e 24.** Il confronto fra fusione all'ingresso e reiniezione dopo i primi tre blocchi del
   decoder potrebbe usare C (blocco 24 da solo) come riferimento al posto di A. Poiché l'effetto cresce scendendo, si
   può valutare se includere un livello singolo più basso (per esempio 20 o 16).
3. **Facoltativo, GPU in sola inferenza.** Valutare i checkpoint intermedi di C e A (passi 2.500, 3.000 e 3.500) sulle
   lettere e sul pilota, per datare la transizione senza nuovi training.

#### Riferimenti

- Newcombe, R. G. (1998). Improved confidence intervals for the difference between binomial proportions based on paired
  data. *Statistics in Medicine*, 17(22), 2635–2650.
- Zou, G. Y., & Donner, A. (2008). Construction of confidence limits about effect measures: A general approach.
  *Statistics in Medicine*, 27(10), 1693–1702.
- Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of
  Procedural Knowledge for Research Agents. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065. Le skill di
  disegno sperimentale e di analisi statistica sono servite a fissare il confronto a tre rami, l'ordine dei run e
  l'analisi appaiata.

## 16. Campione multimodale di revisione: grafici, formule, tabelle e pagine (incarico di Davide del 2026-12-03)

Prima di decidere il mix completo e il confronto fra architetture (blocco 24 o 26, da solo, con fusione all'ingresso o
DeepStack), Davide rivede sul Mac un campione di 180 esempi: 60 per famiglia, 40 candidati di addestramento e 20 di
sviluppo. Solo materiale stampato e pagine singole; nessun job GPU; il riservato resta chiuso.

### 16.1 Riuso e sorgenti

Nel progetto non c'è un generatore di grafici, tabelle o pagine: `synth.py` disegna solo `coord`, `polygon`,
`function` e `shapes`. Si riusano processor e collator F1 (`processing.py`, `collator.py`, `pilota1_dati.esempio`), la
risposta finale del correttore del pilota, la decontaminazione contro pannello-v3 (`decontam.py`, `panel_decontam.py`),
`cieco.shuffled_order` e l'impostazione della revisione cieca (immagine a pixel nativi, test con jsc). La galleria è nuova
perché mostra il gold dopo la risposta.

Le fonti esterne restano fuori: ChartQA val/test, DocVQA val e OCRBench sono nel pannello; il train di ChartQA è GPL-3.0
e non è scaricato; UniMER-1M ha condizioni miste (arXiv; HME100K tolto per diritti); PlotQA, TabMWP, PubTabNet,
DocLayNet e Docmatix non sono nel catalogo e i loro termini non sono verificati. Per tutte vale l'alternativa sintetica.

| Famiglia | Generatore e resa | Origine del gold | Condizioni rilevanti |
| --- | --- | --- | --- |
| Grafici | `mm_grafici.py`: matplotlib 3.11.2 (Agg), font DejaVu Sans e Serif, STIXGeneral nello stile nuovo | tabella sorgente (categorie, serie, valori interi) | DejaVu come in §6; STIX con licenza SIL OFL 1.1, che esclude espressamente i documenti creati coi font |
| Formule | `mm_formule.py`: mathtext di matplotlib, fontset cm (BaKoMa Computer Modern), stix, dejavusans, dejavuserif; stixsans nello stile nuovo | scrittura canonica della sorgente LaTeX | BaKoMa: «Permission to use these fonts (embedding into PostScript, PDF, SVG and printing by using any software) is hereby granted without fee. It is not required to provide any notices about using these fonts.» |
| Tabelle e pagine | `mm_pagine.py`: Pillow 12.3.0 con FreeType 2.14.3 e layout del testo di base, font DejaVu Sans, Serif e Sans Mono, STIXGeneral nello stile nuovo | record strutturato (tabella, scheda tecnica, documento) | come sopra; nomi e codici inventati (Depot, Site, Team, codici senza I, O e Q) |

Nessun file di font entra nel repository e le immagini sono raster.

### 16.2 Piano, split, controlli e regole (registrati prima del job)

**Piano** (`mm_campione.PIANO`). Per famiglia: addestramento 30 singoli e 5 coppie (40 esempi), sviluppo con gli stili
dell'addestramento 8 singoli e 2 coppie (12), sviluppo con uno stile nuovo 6 singoli e 1 coppia (8).
- Grafici: valore, serie e confronto, su barre e linee, con una o due serie; coppie con i nomi della legenda scambiati
  (domanda di serie o di valore), un valore cambiato, due etichette dell'asse x scambiate.
- Formule: trascrizione (polinomi, indici, frazioni, potenze, segni) e dettaglio (esponente o pedice di una lettera,
  numeratore, denominatore); coppie `x+x`/`2x`, segno, frazione capovolta, esponente, pedice, apice che diventa pedice.
- Pagine: cella per riga e colonna, valore con l'unità (accanto, in colonna o nell'intestazione), campo di un documento;
  coppie con una cella cambiata (mai nella classifica), due righe scambiate, l'unità cambiata, una cifra del campo (mai in
  una data o nei termini di pagamento), i nomi di due campi con un codice scambiati. I record sono coerenti: nella
  classifica giocate = vinte + pari + perse e punti = 3 · vinte + pari; nei documenti scadenza = data + termini, analisi
  dopo il ricevimento, partenza dopo l'arrivo. Anche le due varianti di una coppia lo restano.

**Stile nuovo, dallo stesso renderer.** Grafici `stampa-grigia/legenda-sotto` (STIX, grigi, tratteggio e linee
tratteggiate, legenda sotto); formule `stixsans/quadretti` (STIX senza grazie su carta a quadretti); pagine
`stix/puntini` (STIX, nessuna riga, puntini di guida). Misura un cambio di font e d'impaginazione, non di renderer.

**Split prima della resa.** L'unità è l'istanza: le due varianti di una coppia sono la stessa istanza. Ogni cella del
piano ha tre flussi, uno per condizione, seminati da (seme 20261203, famiglia, cella, condizione) con la stessa
distribuzione; un candidato con una chiave già usata nella famiglia (tabella sorgente, scrittura canonica, record) si
scarta. Ogni flusso ha 4 candidati per esempio richiesto; l'elenco con gli stili si scrive in `assegnazione.json` e se ne
registra lo sha256 prima di disegnare. Dopo la resa si prendono, nell'ordine del flusso, i primi candidati validi; gli
altri vanno in `scartati.jsonl` col motivo e nessuno cambia split.

**Controlli di ogni immagine.**
- Lati multipli di 32 e token visivi ≤ 768.
- Testi dentro l'immagine e senza sovrapposizioni.
- Cifre e maiuscole ≥ 10 px (soglia di §4.3) e altezza x ≥ 7 px, misurate con FreeType sui glifi disegnati.
- Gold accettato dalla propria regola e risposta + EOS ≤ 32 token (`max_nuovi_token`).
- Grafici: scala dell'asse y ricostruita dalle tacche, valori disegnati uguali alla tabella, legenda nome → colore,
  legenda fuori dai dati, colore dei dati visibile.
- Formule: sorgente con la stessa scrittura del gold, cifre e lettere disegnate uguali a quelle della formula.
- Pagine: gold ritrovato dalle etichette disegnate, record coerente, testi dentro la cella, nessun testo sulle righe.
- Coppie: stessa domanda e dimensione, gold diversi per la regola, modifica visibile e localizzata (≤ 35% dell'immagine;
  per le formule dentro la formula).

**Processor e collator F1.** Col tokenizer di Violetto su CPU, per ogni esempio:
- codifica di addestramento e di valutazione (contratto `f1-prefill-vuoto`);
- griglia uguale ai lati/16, cioè nessun ridimensionamento, e pixel ricostruiti esatti dalle patch;
- token visivi dopo il merge 2×2;
- lunghezza ≤ 1024 (finestra locale) anche col prompt + 32;
- lotti da 16 col `PackedCollator` del trainer.

**Decontaminazione** contro pannello-v3.
- Scarti: formula visibile uguale a una di UniMER-Test o delle risposte HME di OCRBench, 10-gram dei testi in comune,
  pixel identici.
- Evidenze, senza scarto: pHash entro distanza 4.

**Regole di confronto** (`mm_correttore.py`).
- Numero esatto come decimale, dopo aver tolto i nomi visibili che contengono cifre.
- Nome: una sola opzione.
- Valore con unità: unità esatta, salvo l = L, ml = mL.
- Testo: senza distinguere maiuscole e minuscole.
- Formula: stessa scrittura. Sono uguali le varianti di graffe, spaziatura, dimensione (`\dfrac`, `\left`), sinonimi e
  Unicode; restano diverse `x+x` e `2x`, `2x` e `2\cdot x`, `x^{21}` e `x^21`.

La galleria ne usa una copia JavaScript verificata sugli stessi casi.

**Consegna.** `rapporti/campione-mm-<job>/` con la galleria offline (`galleria/index.html`), il manifest leggero, gli
scarti, le misure del processor e il rapporto. Mix completo, job GPU e i sei training sono un incarico successivo.

### 16.3 Esito (job 32075, 32076 e 32078; `rapporti/campione-mm-32078/`)

- **Tre generazioni CPU** con lo stesso seme, tutte conformi; si consegna la terza.
  - **32075 (`8ef774b`).** Sul cluster Pillow trova FriBiDi e usa il layout raqm: le pagine hanno pixel diversi dalla
    stessa resa sul Mac (dal 2,0% al 9,7%). Il layout di base è fissato in `4e978b7` e registrato nel manifest.
  - **32076 (`ec45880`).** A vista ho trovato record incoerenti, con i gold giusti:
    - 11 grafici con «Q5» o «Q6»;
    - 11 pagine con date fuori ordine o con il nome di una data accanto a un codice;
    - la coppia T33/T60 con una classifica impossibile (12 punti con 5 pari).

    Corretti in `a5910d3` (controllo `pagine/record_coerente`, restrizioni delle coppie di §16.2).
  - **32078 (`df45d60`).** Assegnazione `49103ffb…`, 624 candidati: è il campione consegnato.
- **Campione.**
  - **Composizione:** 180 esempi, 156 istanze, 24 coppie.
  - **Controlli:** 2.366 controlli per immagine superati; processor F1 180/180, collator 15/15 lotti.
  - **Token visivi medi:** grafici 234,6, formule 35,0, pagine 198,5; massimo 288.
  - **Lunghezze:** al più 382 token col prompt di valutazione e 32 nuovi token; risposte al più 22 token più EOS.
  - **Leggibilità:** 10 esempi hanno l'altezza x di 7 px, la soglia, tutti negli stili nuovi STIX.
- **Decontaminazione e scarti.**
  - **Decontaminazione:** nessuno scarto. Una sola evidenza pHash, F11 verso `dynamath/sample9-00000-of-00009:285`
    (distanza 4), non esaminata a vista.
  - **Scarti:** 4 candidati del flusso di addestramento. Tre grafici con la legenda a destra hanno etichette dell'asse x
    sovrapposte; una tabella `mono/tre-righe` è più larga della pagina.
- **Riproducibilità.** Sul Mac la stessa resa ha assegnazione, record, domande e gold uguali.
  - **Pixel:** identici per formule e pagine; 12 grafici a linee differiscono al più di 2 livelli su 255.
  - **Byte:** i PNG differiscono per la compressione.
  - **Identità del codice:** `dirty: true` viene dalla sola riga «submitted» del ledger (diff ricostruito, `acfeb8aa…`).
- **Dopo il job.** Il controllo della classifica ora chiede che esista una riga intera compatibile con le colonne
  visibili; il job non l'ha usato. Sulle 60 pagine del 32078 non trova violazioni.
- **Raccomandazione del rapporto** (§9), da decidere con Davide dopo la revisione:
  - **quote:** per esposizioni (60/15/15/10), registrando anche token visivi e token di risposta;
  - **coppie:** nella proporzione del campione;
  - **stili nuovi:** fuori dall'addestramento;
  - **pagine:** posizione della risposta stratificata per quadrante;
  - **dove generare:** sul cluster, col layout del testo fissato.

  Mix completo, job GPU e i sei training restano un incarico successivo.

## 17. Mix F1 multimodale e percorso di valutazione per le sei architetture (incarico di Davide del 2026-12-03)

Davide ha confermato tutte le 180 gold del campione 32078: le sette discrepanze della sua prima risposta erano suoi
errori di lettura o trascrizione. Anche F11 è chiuso: la somiglianza con DynaMath era accidentale. Questo incarico
prepara su CPU dati e punteggi; GPU e training sono un incarico successivo.

### 17.1 Piano registrato prima della generazione (`src/limite_vl/mm_mix.py`)

- **Esposizioni:** 57.676 in una epoca a batch 16 (3.605 passi): 34.606 geometria, 8.651 grafici, 8.651 formule, 5.768
  tabelle o pagine singole. Le quote sono per esposizione.
- **Geometria:** dal mix del confronto fra livelli (`data/f1/zero-1`). Coppie del pilota (3.600), coppie con le lettere
  scambiate (1.200) ed elenco sulle coppie delle lettere (366) restano intere. Mix ampio ed elenco sul mix ampio si
  riducono con la stessa frazione (0,5607): quota per origine e compito coi resti più grandi, dentro lo strato le scene
  con l'hash più basso. Restano tutti i 32 compiti geometrici.
- **Famiglie nuove:** stessi generatori, compiti e tipi di coppia del campione. I compiti sono otto (grafici: valore,
  serie, confronto; formule: trascrizione, dettaglio; pagine: cella, unità, campo): il rapporto 32078 diceva «nove» per
  un mio errore di conteggio.
  - Coppie nella proporzione del campione, 16 esempi su 60: 1.153 coppie per grafici e formule, 769 per le pagine, in
    parti uguali fra i tipi.
  - Singoli in parti uguali fra i compiti di grafici e pagine; formule trascrizione e dettaglio 19 a 11.
  - I 120 esempi di addestramento del campione 32078 entrano nel training col loro split; le istanze nuove completano le
    quote (seme 20261204, prefisso `mm1-`), con le chiavi di tutti i 624 candidati del campione escluse.
  - Pagine: posizione della risposta bilanciata per quadrante in ogni flusso, contando il campione.
- **Sviluppo sintetico per famiglia:** 240 esempi con gli stili dell'addestramento (pacchetto `mm-sviluppo`) e 120 con lo
  stile riservato allo sviluppo (`mm-sviluppo-stile-nuovo`; stesso renderer, altro font e impaginazione), con la stessa
  quota di coppie; più i 60 esempi di sviluppo del campione 32078 nei rispettivi pacchetti.
- **Supplemento esterno:** i 124 esempi del 32090 (64 PlotQA, 60 UniMER) solo nel pacchetto `supplemento-32090`.
- **Ordine:** seme 0 del trainer, fissato una volta per le sei varianti; impronte in `manifest.json` (`ordine`) e
  `ordine.tsv` (passo, posizione, scena, sha256 del PNG).

### 17.2 Correttore e punteggio dei pacchetti multimodali

`src/limite_vl/mm_punteggio.py`, ingresso unico `scripts/f1_mm_punteggio.py` sulle predizioni scritte dal trainer.
- **Nomi senza opzioni** (PlotQA «serie» e «massimo»): i nomi ammessi sono quelli del `contesto`; un altro nome del
  grafico è errato, due nomi diversi rendono la risposta contraddittoria.
- **«Valore» del supplemento:** corretto se |r − g| ≤ 0,05·|g|, estremi inclusi, in aritmetica decimale esatta; con gold
  zero è corretto solo lo zero. I numeri dei pacchetti sintetici restano a confronto esatto.
- **Correzioni emerse sui gold reali:** il punto finale si toglie anche dal gold delle formule (tre gold UniMER finiscono
  con «.»), e un nome che finisce col punto («Yemen, Rep.») si riconosce anche senza.
- **Completezza:** con ID mancanti, duplicati o inattesi, o campi non ammessi, nessuna metrica (`valido: false`, uscita 2).
- PlotQA e UniMER si riportano separati; i pacchetti sintetici per famiglia e compito, con le coppie.
- `scripts/supplemento_indipendente.py recupera` ora si ferma se manca un'immagine attesa di una fonte richiesta.

### 17.3 Coppia riservata esposta per errore

Il 2026-12-03T16:59:27Z, durante la verifica del supplemento, sono stati mostrati i primi 900 byte della prima riga di
`data/pilota-1/insiemi-1/coppie.jsonl`: domanda e modifica della coppia `pilota1-riservato-quadrant-0000`. L'ID è stato
confermato dai soli nomi (campi `coppia`, `scena`, `membro`). Lo stesso controllo ha stampato anche 42 identificativi di
generazione (`chiave`/`key`) di altre righe riservate di quadrant, senza domande né risposte.
- **Esclusione:** `pilota1_correttore.ESCLUSE` toglie entrambe le varianti dal punteggio cieco del riservato (299 coppie
  di quadrant invece di 300); `scripts/pilota1_punteggio.py` toglie le loro predizioni e registra l'esclusione.
- **Artefatti:** insiemi e chiavi del job 31880 restano intatti.

### 17.4 Job

- `slurm/f1_mm_prep_cpu.sbatch`: test, poi `scripts/f1_mm.py prepara` → `data/f1/mm-1` (chiavi in `data/f1/mm-1-chiave`).
- `slurm/f1_mm_collaudo_cpu.sbatch` (`afterok` dalla preparazione): `scripts/f1_mm_collaudo.py` con
  `config/runs/f1-mm-1-collaudo.json` (F1/3, blocco 24, pacchetti multimodali nelle valutazioni) → `outputs/f1-mm-1/`.

### 17.5 Esito (job 32091-32096; `rapporti/f1-mm-32093/` sul Mac)

**Dati e punteggi pronti per il collaudo delle sei architetture.**
- **Job:**
  - 32091 si è fermato nell'ultimo calcolo (pHash già intero), uscite parziali in `data/f1/mm-1-fallito-32091`;
  - 32093 (`bade7b1`) conforme;
  - collaudo 32094 conforme, 40/40;
  - 32096 (`5372b40`): assegnazione, selezione, ordine e tar di training del 32091 e del 32093 uguali byte per byte;
  - 32095 fermato dal prologo, launcher corretto.
- **Percorsi su Lagrange:**
  - dati in `data/f1/mm-1` (833 MB), chiavi in `data/f1/mm-1-chiave`;
  - collaudo in `outputs/f1-mm-1/collaudo-32094/`, riproducibilità in `outputs/f1-mm-1/riproducibilita-32096.tsv`.
- **Impronte:**
  - `selezione.jsonl` `f356b216…`, `ordine.tsv` `0b4448b0…`, `png/addestramento.tar` `e5e75b78…`;
  - flusso del trainer `19c2d850…` (seme 0, 3.605 passi), con le immagini `7c9cade4…`;
  - `manifest.json` `4f3de586…`.
- **Mix:**
  - geometria 34.606 (33.197 immagini, 1.409 ripetute), grafici 8.651, formule 8.651, pagine 5.768;
  - immagini nuove mai ripetute;
  - token visivi 74,6 / 15,1 / 2,2 / 8,1%;
  - coppie 2.583 di geometria, 1.153 + 1.153 + 769 nuove;
  - 846 candidati scartati e sostituiti.
- **Sviluppo:**
  - `mm-sviluppo` 756 (102 coppie);
  - `mm-sviluppo-stile-nuovo` 384 (51);
  - `supplemento-32090` 124;
  - copie di zero-1 e `pilota-sviluppo`.
- **Controlli:**
  - separazione tutta a 0;
  - nessun testo né pixel del pannello;
  - 200 vicini pHash tenuti come evidenze (196 formule);
  - processor 24.210/24.210.
- **Punteggio:**
  - gold → 124/124 sul supplemento (PlotQA 64/64, UniMER 60/60) e tutte corrette sui pacchetti sintetici;
  - controlli mirati superati (P01, nomi, tolleranza, gold zero, formule, completezza).
- **Punti aperti:**
  - quadranti delle pagine nello stile nuovo, solo a destra per campo e unità;
  - vicini pHash, se si vuole la quarantena;
  - `logica.js` della galleria 32078 con le regole precedenti.

## 18. Sei architetture F1 sul mix multimodale (incarico di Davide del 2026-12-03)

Scegliere come passare le informazioni visive da SigLIP2 a Violetto. Questo incarico implementa e collauda le sei
configurazioni sul mix `data/f1/mm-1` e chiude due verifiche sui dati. I sei training completi restano fuori.

### 18.1 Varianti (blocchi indicizzati da zero)

| | Principale | Ausiliari |
| --- | --- | --- |
| A | 24, da solo | nessuno |
| B | 24 | 8 e 16 sommati all'ingresso |
| C | 24 all'ingresso | 8 dopo il blocco 0 del decoder, 16 dopo il blocco 1 |
| D | 26, da solo | nessuno |
| E | 26 | 8, 16 e 24 sommati all'ingresso |
| F | 26 all'ingresso | 8, 16 e 24 dopo i blocchi 0, 1 e 2 del decoder |

- **Backbone:** SigLIP2 SO400M NaFlex e Violetto congelati, con MUDD e xSA nativi. Posizione 2D aggiuntiva e
  modifiche ai value embeddings sono rinviate.
- **Principale:** proiettore 4608 → 2560 → 1280 e delimitatori coi pesi iniziali del job 32045 (`5a0d619a…`). Il 24
  riceve `post_layernorm(hidden_states[25])`, il 26 `last_hidden_state`.
- **Ausiliari** (`VLConfig.vision_aux`, `src/limite_vl/modeling.py`):
  - uscita del blocco k (`hidden_states[k + 1]`, senza `post_layernorm`), catturata con un forward hook nella stessa
    passata del principale;
  - LayerNorm per patch senza parametri, lo stesso 2×2, MLP indipendente 4608 → 1280 → 1280 con GELU;
  - prima matrice e primo bias U(±1/√4608) dal generatore CPU col seme `20261203·100 + k`, seconda matrice e bias
    d'uscita a zero: B e C partono dagli stessi byte, come E e F;
  - somma diretta sulle sole posizioni `<|image_pad|>`. Con la fusione l'uscita si somma, in float32, a quella del
    principale prima della RMSNorm iniziale (tap `x0` del MUDD). Con la reiniezione si somma all'uscita del blocco j del
    decoder con un forward hook, armato dagli embedding nel prefill e consumato una volta (un residuo non consumato è
    un errore).
- **Ricetta del 31992:** NorMuon (lr 0,012) su tutte e sole le matrici (`limite-vl-f1/4`, campo `rami_ausiliari`),
  AdamW su bias e delimitatori. I gruppi effettivi dell'ottimizzatore si verificano a ogni costruzione: ogni tensore
  addestrabile compare una volta, nell'ottimizzatore assegnato.
- **Mix:** 57.676 esposizioni in 3.605 passi a batch 16, ordine congelato, schedule sui 3.605 passi.

### 18.2 Controlli registrati prima dei job

- **Passo zero:** logit di B e C uguali bit per bit a quelli di A, di E e F a quelli di D (tolleranza dichiarata 0), in
  valutazione e in addestramento, sullo stesso lotto: griglia rettangolare, padding, una riga con due immagini.
- **Estrazione:** blocchi 0..principale eseguiti una volta per gruppo; ingresso di ogni ramo uguale a
  `hidden_states[k + 1]` dell'encoder intero.
- **MUDD:** perturbazione N(0, 0,02²) della seconda matrice di un ramo alla volta.
  - Fusione: cambia `x0` nelle sole posizioni immagine.
  - Reiniezione: `x0` e uscite dei blocchi precedenti uguali, prima differenza all'uscita del blocco assegnato (uscita
    grezza del blocco uguale).
  - Si registra ciò che MUDD riceve ai siti 24 (`x0`, `x12`, `x24`) e 47 (`x0`, `x23`, `x47`).
- **Solo testo:** logit uguali a Violetto senza hook.
- **Cache:** generazione con la cache contro forward completo con residui non nulli (seconde matrici N(0, 0,1²)):
  |Δ logit| ≤ 1,0 sui logit dopo il softcap (in bf16 l'ulp vale 0,125 sopra 16), token greedy uguali salvo
  quasi-pareggi, reiniezione una volta nel prefill. Si registrano anche la stessa misura senza residui e l'effetto dei
  residui sugli stessi passi.
- **Collaudo GPU:** 12 passi reali per variante, coi lotti e l'ordine del run.
  - Gradiente e aggiornamento delle due matrici di ogni ramo: al primo passo gradiente nullo sulla prima, non nullo
    sulla seconda; dal secondo passo il gradiente arriva alla prima.
  - Congelamento; checkpoint multilivello ricaricato con gli stessi logit; ogni variante rifiuta i checkpoint delle
    altre.
  - Misure: parametri, memoria di picco, tempo per passo senza i primi due, latenza di prefill sugli stessi ingressi
    (anche il grafico PlotQA più lungo del supplemento); stima delle ore dei run completi con l'intervallo.
- **Pronta per il run completo:** una variante lo è se passa tutti i suoi controlli e quelli comuni.

### 18.3 Job

- `slurm/f1_architetture_prep_cpu.sbatch`: test (`tests/test_f1_architetture.py` con un Violetto piccolo vero, 48
  blocchi e MUDD ai siti 24 e 47, e regressioni), poi `scripts/f1_architetture.py inizializza` →
  `outputs/f1-architetture-1/iniziale/<X>` e `iniziale.json`.
- Sul Mac: `scripts/f1_architetture.py configura` → `config/runs/f1-architetture-1-<X>.json` con lo sha256 dei pesi
  iniziali.
- `slurm/f1_architetture_collaudo.sbatch` (GPU, breve): `scripts/f1_architetture.py collaudo` →
  `outputs/f1-architetture-1/collaudo-<job>/`, coi trainer di ogni variante in cartelle dedicate.
- `slurm/f1_mm_verifiche_cpu.sbatch`: `scripts/f1_mm_verifiche.py` → `outputs/f1-mm-1/verifiche-<job>/`.

### 18.4 Verifiche sui dati

- **pHash.** Il 32093 ha registrato 278 evidenze sui candidati esaminati, al più tre vicini per immagine
  (`campione_mm.Decontaminazione.dopo`), e nel manifest le prime 200 cadute negli esempi scelti (135 PNG). Si
  ricalcolano tutte le corrispondenze entro distanza 4 sui soli esempi scelti, senza tagli, con lo stesso indice:
  - esempi delle famiglie nuove e del campione 32078 (training e i due pacchetti di sviluppo);
  - a parte, la geometria del training e il supplemento 32090;
  - riepilogo per split, famiglia e benchmark;
  - F11 conserva l'esito noto: somiglianza accidentale.

  I casi più vicini e un campione stratificato degli altri si guardano in fogli con le sole immagini, senza domande né
  soluzioni dei benchmark. Il mix congelato resta intatto.
- **Campione storico.** I 186 esempi di `f1-addestramento-campione` si incrociano col training nuovo in tre classi che
  sommano a 186: stessa immagine e stessa domanda, immagine presente solo con altre domande, immagine assente. Il
  riservato del pilota resta chiuso.

### 18.5 Esito della prima serie (job 32106-32111; `rapporti/f1-architetture-32110-32113/` sul Mac)

- **Preparazione.** Il 32106 si è fermato su un solo controllo: `uniform_` in float32 arriva al limite ±1/√4608
  arrotondato, che supera di poco quello in doppia precisione. Corretto il controllo (`860124b`), il 32108 è conforme:
  pesi iniziali in `outputs/f1-architetture-1/iniziale`, A = D = 32045 (`5a0d619a…`), B = C (`3577f719…`), E = F
  (`e595a517…`). Config `config/runs/f1-architetture-1-<X>.json` (`7511393`).
- **Verifiche sui dati.** Il 32107 risolveva in modo incompleto gli elementi dei benchmark con più immagini; il 32109
  (`860124b`) è conforme. I risultati sono al punto successivo.
- **Collaudo GPU** (32110, `7511393`, H100 NVL, 431 s): conforme, 136 controlli su 136, sei varianti pronte per la regola
  di §18.2.
  - **Passo zero:** B e C uguali bit per bit ad A, E e F a D, in valutazione e in addestramento.
  - **Fusione:** una perturbazione cambia `x0` nelle sole posizioni immagine (fino a 3,8-4,3; nessuna posizione di testo)
    e tutti i tap dei siti 24 (`x0`, `x12`, `x24`) e 47 (`x0`, `x23`, `x47`).
  - **Reiniezione:** `x0` resta uguale anche nei tap; la prima uscita diversa è quella del blocco assegnato (C: 0 e 1;
    F: 0, 1 e 2), mentre la sua uscita grezza resta uguale. Cambiano `x12`, `x24`, `x23` e `x47`.
  - **Cache contro forward** con residui non nulli: |Δ logit| ≤ 0,67, nessun token diverso, reiniezione una volta nel
    prefill. Nelle varianti C e F l'effetto dei residui σ = 0,1 sugli stessi passi (0,45-1,38) non supera di 4 volte la
    differenza fra i due percorsi: la misura non discrimina un errore della reiniezione, che il registro delle
    reiniezioni verifica direttamente.
  - **12 passi:** gradienti attesi (prima matrice ferma al primo passo, poi raggiunta), backbone congelati, checkpoint
    ricaricati con gli stessi logit, rifiuto dei checkpoint delle altre varianti.

  | | Parametri | Memoria di picco | s/passo (mediana) | Prefill PlotQA lungo | Ore stimate (intervallo) |
  | --- | --- | --- | --- | --- | --- |
  | A | 15.079.680 | 39,76 GiB | 1,030 | 0,148 s | 1,56 (1,36-2,67) |
  | B | 30.158.080 | 40,08 GiB | 0,996 | 0,149 s | 1,53 (1,40-2,63) |
  | C | 30.158.080 | 40,08 GiB | 1,023 | 0,150 s | 1,56 (1,41-2,64) |
  | D | 15.079.680 | 39,75 GiB | 1,093 | 0,158 s | 1,64 (1,45-2,75) |
  | E | 37.697.280 | 40,26 GiB | 1,081 | 0,158 s | 1,63 (1,46-2,72) |
  | F | 37.697.280 | 40,26 GiB | 1,107 | 0,159 s | 1,66 (1,48-2,77) |

- **Scala nel punto della somma** (32111, CPU, pesi iniziali di A e D, cinque scene del lotto diagnostico). Mediana
  dell'RMS per posizione immagine in A: embedding, dove si somma la fusione, 0,20; `x0` 1,0; uscita del blocco 0 28,5,
  del blocco 1 356, del blocco 2 2.854 (blocco 3: 4.278; 11: 93; 23: 29). Rapporti sull'embedding: 142, 1.771 e
  14.208 ai tre siti della reiniezione; D è quasi uguale.
  - Sono gli stessi ordini di grandezza del rapporto fra i gradienti dei rami fusi e reiniettati nel 32110: prima
    matrice al passo 1, 1,2-1,6·10⁻² nei rami fusi contro 4,8·10⁻⁵ e 3,4·10⁻⁶ in C, 5,8·10⁻⁵, 4,1·10⁻⁶ e 4,9·10⁻⁷ in F.
  - Con la stessa scala d'uscita, un residuo reiniettato ha un effetto relativo da 142 a 14.208 volte più piccolo di uno
    fuso. NorMuon normalizza la grandezza dell'aggiornamento, salvo dove pesano gli epsilon: 10⁻⁶ in Polar Express,
    10⁻⁸ in AdamW sui bias. Gli epsilon smorzano i primi aggiornamenti dei rami reiniettati, poco per la prima matrice,
    di più per il primo bias e per i siti profondi.
  - **Lettura:** C e F sono pronte per la regola registrata, ma partono con un segnale da 2 a 4 ordini di grandezza più
    debole. Come trattarlo prima dei run completi resta una decisione di Davide: ricetta registrata, epsilon in scala
    o una scala del residuo. La ricetta non si cambia senza il suo via libera.
- **pHash senza tagli** (32109, tutte le voci di `pannello-v3` entro distanza 4).
  - **Esempi delle famiglie nuove e del campione 32078:** 24.210 immagini, 166 con corrispondenze, 273 corrispondenze
    verso 86 voci (distanza 2: 39; 4: 234).
    - Per split: training 160 immagini e 258 corrispondenze; `mm-sviluppo` 4 e 8; `mm-sviluppo-stile-nuovo` 2 e 7.
    - Per famiglia: formule 163 e 269, grafici 3 e 4, pagine 0.
    - Per benchmark (corrispondenze): DynaMath 144, MUIRBench 60, MathVision 20, MathVista 20, We-Math 9, MMStar 6,
      ChartQA 5, UniMER-Test 5, DocVQA 4.
  - **Geometria del training:** 33.197 immagini, 96 con corrispondenze, 366 corrispondenze verso 107 voci (distanza
    0: 21; 2: 119; 4: 226), quasi tutte verso DynaMath (279).
  - **Supplemento 32090:** nessuna corrispondenza su 124 immagini.
  - **Rispetto al 32093:** le 200 righe del manifest stanno tutte nel taglio a tre vicini riprodotto (245 corrispondenze
    su 165 PNG). Senza taglio sono 272 su 165 PNG: 27 oltre il terzo vicino.
  - **F11** è ritrovata con la voce nota (somiglianza accidentale, job 32081).
  - **Revisione a vista** (46 casi in 8 fogli, nessun pixel identico, più la sola corrispondenza di geometria del
    training fuori dalla revisione del 2026-11-11, `pilota1-addestramento-coords-0012-a` contro MV-MATH:359 a distanza
    4, foglio del 32111): tutti a contenuto diverso.
    - Figure piccole e centrate contro DynaMath 44.
    - Formule e grafici contro immagini di benchmark senza relazione col contenuto.
    - Un piano cartesiano con tre punti contro una rosa dei venti.
  - **Esito:** nessun possibile duplicato nel training; il mix congelato resta intatto.
- **Campione storico:** dei 186 esempi di `f1-addestramento-campione`, 106 hanno nel training nuovo la stessa immagine e
  la stessa domanda, 2 l'immagine solo con altre domande, 78 nessuna immagine; somma 186.

## 19. Ricetta con la LayerNorm per patch appresa (decisione di Davide del 2026-12-04)

Per i training completi delle sei varianti la LayerNorm per patch prima del 2×2 diventa appresa, con γ e β propri del
proiettore principale (tutte le varianti) e di ciascun ramo ausiliario (B, C, E, F). La serie 1 di §18 (config,
pesi iniziali del 32108, collaudo 32110 e suoi checkpoint) resta com'è. La LayerNorm dopo il 2×2 è un esperimento
successivo.

### 19.1 Ricetta e codice

- **Parametri:** γ e β da 1.152 elementi (canali di SigLIP2) per ogni proiettore, γ = 1 e β = 0 all'inizio, in AdamW
  con weight decay zero. Il gruppo è proprio, con gli stessi lr, betas ed eps, qualunque sia il `weight_decay` della
  config. NorMuon resta su tutte e sole le matrici, AdamW su bias e delimitatori.
- **Backbone:** SigLIP2, compresa la `post_layernorm`, e Violetto restano congelati.
- **Codice:**
  - `projector_input_norm: "layernorm-affine"` (`limite_vl.modeling.PatchAffine`, `norm.weight` e `norm.bias`); i rami
    usano la norm del principale (`aux_input_norm`).
  - γ e β si applicano all'uscita di `F.layer_norm` senza parametri come y·γ + β, quindi coi valori iniziali y·1 + 0 = y
    esattamente: il modello nuovo deve dare gli stessi logit bit per bit della serie 1.
  - `load_adapter` rifiuta un adapter dell'altra serie (vl_config e insieme dei tensori); `load_adapter_state` carica
    da un dizionario.
- **Configurazioni:** serie `f1-architetture-2` (`config/runs/f1-architetture-2-<X>.json`, formato `limite-vl-f1/4`),
  uguali alla serie 1 salvo `projector_input_norm` e pesi iniziali.
- **Pesi iniziali:** i tensori del 32108 copiati uguali, più γ e β (`scripts/f1_architetture.py estendi`).
- **Parametri addestrabili:** +2.304 per proiettore. A e D 15.081.984, B e C 30.164.992, E e F 37.706.496.

### 19.2 Controlli registrati prima dei job

Tutti i controlli di §18.2 sulle config nuove, più:
- **Pesi iniziali:** tensori della serie 1 uguali, γ = 1 e β = 0 in float32 da 1.152 elementi; A = D, B = C, E = F byte
  per byte; vl_config diverso solo nella norm.
- **Passo zero rispetto alla versione precedente:** stessi ingressi nel modello della serie 1 coi suoi pesi iniziali
  e nel modello nuovo. Devono essere uguali bit per bit (tolleranza dichiarata 0), in valutazione e in addestramento,
  logit, embedding, `x0`, uscite dei blocchi del decoder e tap del MUDD.
- **Compatibilità coi checkpoint del 32110:**
  - il modello della serie 1 li rilegge col codice nuovo;
  - estesi con γ = 1 e β = 0, nel modello nuovo danno gli stessi logit (tolleranza 0, rami addestrati non nulli);
  - le due serie rifiutano i checkpoint dell'altra.
- **Ottimizzatore:** γ e β in AdamW con weight decay zero nei gruppi effettivi (anche a ogni costruzione nel trainer).
- **12 passi:**
  - nel principale, gradiente e aggiornamento effettivo di γ e β a ogni passo;
  - nei rami, gradiente nullo su γ, β e prima matrice al primo passo e non nullo al secondo, dopo il primo
    aggiornamento della seconda matrice;
  - almeno un aggiornamento effettivo di γ e β (il valore float32 cambia) entro i 12 passi, col primo passo registrato;
  - γ e β addestrati nel checkpoint, ricaricato con gli stessi logit.

  Previsione dal 32110: nel ramo 24 di F l'aggiornamento di `fc1.bias` al passo 1 vale circa 5·10⁻⁹ per elemento. Per
  γ, che parte da 1, è sotto il mezzo ulp di float32 (6·10⁻⁸): nei rami reiniettati profondi γ può restare fermo nei
  primi passi anche col gradiente già arrivato.
- **Pronta per il run completo:** una variante lo è se passa tutti i suoi controlli e quelli comuni.

### 19.3 Job

- `slurm/f1_architetture_ln_prep_cpu.sbatch`: test e regressioni, poi `scripts/f1_architetture.py estendi` →
  `outputs/f1-architetture-2/iniziale/<X>` e `iniziale.json`.
- Sul Mac: `scripts/f1_architetture.py configura --serie f1-architetture-2` → `config/runs/f1-architetture-2-<X>.json`.
- `slurm/f1_architetture_ln_collaudo.sbatch` (GPU, breve): `collaudo --serie f1-architetture-2` coi pesi iniziali e il
  collaudo 32110 della serie 1 → `outputs/f1-architetture-2/collaudo-<job>/`.

### 19.4 Esito (job 32112-32113; `rapporti/f1-architetture-32110-32113/` sul Mac)

- **Preparazione** (32112, CPU, `8a83770`): conforme.
  - Test e regressioni: 475 controlli superati, nessuno fallito.
  - `estendi`: 8 controlli su 8. Pesi iniziali in `outputs/f1-architetture-2/iniziale/<X>`: A = D `6da17096…`, B = C
    `5f357725…`, E = F `84b3c1b1…`.
  - Config della serie 2 (`c7338a1`): A `9f78c69d…`, B `96a194f5…`, C `67c33b37…`, D `75b488c4…`, E `0e5c3157…`, F
    `939ba5a5…`.
- **Collaudo GPU** (32113, `c7338a1`, H100 NVL, 476 s): conforme, 169 controlli su 169 (i 136 del 32110 più 33 nuovi),
  sei varianti pronte.
  - **Passo zero rispetto alla serie 1** (tolleranza 0): uguali bit per bit in valutazione logit, embedding, `x0`, uscite
    dei blocchi 0-3 e tap del MUDD, in addestramento i logit. La loss del primo passo coincide (6,928326 per A, B, C;
    6,630686 per D, E, F). Perturbazioni e cache danno esattamente gli stessi valori del 32110.
  - **Checkpoint del 32110:** il modello della serie 1 li rilegge col codice nuovo; estesi con γ = 1 e β = 0 danno nel
    modello nuovo gli stessi logit (differenza 0). Le due serie rifiutano i checkpoint dell'altra.
  - **Ottimizzatore:** γ e β in AdamW con weight decay zero, ogni parametro addestrabile una volta.
  - **γ e β del principale:** gradiente e aggiornamento effettivo a ogni passo.
  - **γ e β dei rami:** gradiente nullo e valori fermi al passo 0; dal passo 1, dopo il primo aggiornamento della seconda
    matrice, gradiente non nullo e valore float32 cambiato in tutti i rami.
    - Gradiente di γ al passo 1: 3,8-9,2·10⁻⁴ nei rami fusi; 2,3-3,5·10⁻⁶ dopo il blocco 0, 1,0-1,6·10⁻⁷ dopo il blocco 1,
      1,4·10⁻⁸ dopo il blocco 2 (F 24).
    - Dopo 12 passi restano uguali a 1 soltanto 2 elementi di γ su 1.152 nel ramo 16 di F e 7 nel ramo 24.
    - Al passo 11 l'aggiornamento di γ è più piccolo che nei rami fusi di 2,2-2,6 volte dopo il blocco 0, 7,6-9,4 dopo
      il blocco 1 e 37-43 dopo il blocco 2.
    - La previsione di §19.2 (γ fermo nei primi passi dei rami profondi) non si è avverata come blocco; resta
      l'asimmetria di scala di §18.5.
  - **Checkpoint del passo 12:** contiene γ e β addestrati e si ricarica con gli stessi logit.
  - **Traiettoria:** nei 12 passi la loss differisce dalla serie 1 al più di 0,013-0,037.
  - **Misure:**

    | | Parametri | Memoria di picco | s/passo (mediana) | Prefill PlotQA lungo | Ore stimate (intervallo) |
    | --- | --- | --- | --- | --- | --- |
    | A | 15.081.984 | 39,84 GiB | 1,032 | 0,149 s | 1,56 (1,36-2,71) |
    | B | 30.164.992 | 40,32 GiB | 1,016 | 0,149 s | 1,54 (1,40-2,68) |
    | C | 30.164.992 | 40,33 GiB | 1,037 | 0,150 s | 1,56 (1,41-2,72) |
    | D | 15.081.984 | 39,83 GiB | 1,101 | 0,157 s | 1,65 (1,46-2,79) |
    | E | 37.706.496 | 40,57 GiB | 1,086 | 0,158 s | 1,64 (1,47-2,74) |
    | F | 37.706.496 | 40,57 GiB | 1,104 | 0,159 s | 1,66 (1,48-2,75) |

    Sei run completi: 9,6 ore GPU (8,6-16,4). L'alto dell'intervallo è dominato dalle valutazioni senza correzione;
    GPU assegnata e lotti oltre i primi 12 restano incertezze in più.
- **Pronte per i run completi:** le sei config `config/runs/f1-architetture-2-<X>.json`, che partono solo col via libera
  di Davide.
- **Decisione aperta prima di C ed F:** come trattare la scala dei rami reiniettati.
  - Il clipping a norma 1,0 divide i gradienti per la norma totale (32-93 nei primi passi di A), dominata dal principale.
  - Nei rami reiniettati i gradienti per elemento di bias, γ e β finiscono sotto l'epsilon di AdamW.
  - Opzioni nel rapporto, §9:
    1. ricetta registrata;
    2. residuo in scala con lo stato, `h + rms(h).detach() · r`: la proposta di Claude, una modifica dell'architettura
       che richiede un nuovo collaudo breve di C ed F;
    3. clipping per ramo, non proposto.

  Senza decisione restano le config collaudate.

## 20. Diagnosi dei rami ausiliari al passo 12 (incarico di Davide del 2026-12-04)

**Scopo.** Decidere per C ed F fra somma diretta e collaudo di un residuo riscalato (§19.4, decisione aperta). Si misura
con sola inferenza quanto incidono i rami sui checkpoint del passo 12 del collaudo 32113 (B, C, E, F). Nessun peso
aggiornato, nessuna implementazione del residuo riscalato, nessun training.

### 20.1 Protocollo

- **Campione:** regola e seme 20261204 nel commit `7b632dd`; ID dal job 32127, registrati nel commit `c965fd0` prima
  della diagnosi (`config/diagnosi/f1-architetture-2-rami-campione.json`, sha256 `fede23cf…`). 40 esempi di sviluppo:
  - geometria v4, 2 per famiglia;
  - grafici, formule e pagine, 4 per stile noto e 4 per stile nuovo;
  - 4 PlotQA, compresi i due grafici da 40×76 patch;
  - 4 UniMER.
  Il riservato resta chiuso.
- **Condizioni:** tutti i rami accesi, ripetizione, un ramo spento alla volta, tutti spenti. Il ramo si spegne con la
  sua uscita a zero, cioè con un contributo +0 nel punto della somma, e gli stessi pesi.
- **Forward:** completo, senza cache, in `eval()`, a batch 1, con la risposta di riferimento come continuazione fissa;
  logit sulle posizioni che predicono la risposta, dal primo token a `<|endoftext|>`.
- **Misure sulle posizioni immagine:**
  - RMS del ramo e dello stato nel punto della somma, e loro rapporto;
  - elementi cambiati dopo l'arrotondamento al bf16 e RMS scritta;
  - effetto su logit e loss della risposta.
- **Codice:** `scripts/f1_architetture_diagnosi.py` (`campione`, `diagnosi`), test `tests/test_f1_architetture_diagnosi.py`
  (70 controlli), launcher `slurm/f1_architetture_diagnosi_campione.sbatch` e `slurm/f1_architetture_diagnosi.sbatch`.
- **Dispositivo:** CPU, perché la GPU non era nominata nella richiesta; confronti interni allo stesso dispositivo.

### 20.2 Esito (job 32127 e 32131; `rapporti/f1-diagnosi-rami-32127-32131/` sul Mac)

- **Job:** 32127 (CPU, `7b632dd`) conforme, test 70/70. 32131 (CPU, 12 CPU, 51 min, `8c94348`) conforme, 24 controlli
  su 24. Ripetizione identica in 160 casi su 160; interruttore attivo solo nel punto della somma; pesi invariati.
- **Il ramo produce un residuo:** sì, ovunque della stessa ampiezza (RMS mediano 0,0029-0,0031).
- **Rapporto col suo stato:**
  - 1,5·10⁻² nei rami fusi;
  - 1,0·10⁻⁴ dopo il blocco 0;
  - 8,3·10⁻⁶ dopo il blocco 1;
  - 1,0·10⁻⁶ dopo il blocco 2 (F 24).
- **Il decoder lo conserva:**
  - nei rami fusi cambia l'88-89% degli elementi e la differenza scritta vale il residuo intero;
  - nei reiniettati cambia il 2,4-2,5% degli elementi dopo il blocco 0, lo 0,20% dopo il blocco 1 e lo 0,024% dopo il
    blocco 2;
  - nei reiniettati la differenza scritta sono salti di un ulp bf16 (quota scritta 0,28, 0,08, 0,03).
- **Il contributo arriva alle predizioni:**
  - nei rami fusi sì, con un effetto additivo e un verso: spegnendo tutti i rami peggiorano 35 esempi su 40 in B e 38 in
    E (Δloss mediana +0,49 e +0,62);
  - nei reiniettati no: max|Δlogit| vale 0,38-0,50 con uno o tutti i rami spenti, KL circa 0,001, Δloss senza verso (C
    18 peggiorano e 22 migliorano, F 22 e 18; test dei segni p = 0,64);
  - sugli stessi esempi, |Δloss| di C è il 3,5% di quello di B (mediana) e quello di F il 2,0% di quello di E.
- **Proposta di Claude:** collaudo mirato della scala in C ed F, con `h + rms(h).detach() · r` (§19.4, opzione 2), prima
  dei loro run completi; B ed E restano con la somma diretta.
  - Stima ottimistica, con crescita proporzionale alla lr cumulata: il rapporto dei rami fusi si raggiungerebbe verso il
    passo 160 dopo il blocco 0, verso il 1.700-1.760 dopo il blocco 1, e mai dopo il blocco 2.
  - La decisione spetta a Davide.
- **Limiti:**
  - un checkpoint per variante al passo 12 (lr fra l'1% e il 12% del picco);
  - CPU;
  - teacher forcing;
  - 40 esempi;
  - nessun controllo con perturbazioni casuali.

## 21. Reiniezione riscalata in C e F (incarico di Davide del 2026-12-04)

**Domanda.** A parità di pesi iniziali e minibatch, riscalare la reiniezione visiva aumenta la probabilità che Violetto
assegna alle risposte di riferimento al passo 12? Si confrontano C ed F con la somma diretta (collaudo 32113, diagnosi
32131) e le stesse varianti con la somma riscalata. Fuori dall'incarico: i training da 3.605 passi e il riservato.

### 21.1 Unica modifica: la somma nei punti di reiniezione

Per ogni token immagine valido, h è lo stato in uscita dal blocco del decoder prima della somma e r il residuo del
proiettore ausiliario; lungo la dimensione dei canali:

```
h32 = h.float()
scala = h32.detach().square().mean(dim=-1, keepdim=True).sqrt()
h_out = (h32 + scala * r.float()).to(h.dtype)
```

- **Gradiente:** fermato soltanto sulla scala; la via diretta di h (∂h_out/∂h = identità) e quella di r
  (∂h_out/∂r = scala) restano differenziabili.
- **Codice:** `modeling.reinjection_sum`, `VLConfig.aux_reinjection` ("diretta" | "rms"; "rms" solo con rami
  reiniettati); trainer `limite-vl-f1/5` = F1/4 più `reiniezione`; config `config/runs/f1-architetture-2-rms-{C,F}.json`
  (sha256 `4825817e…` e `ef4527a3…`), uguali alla serie 2 (`67c33b37…`, `939ba5a5…`) salvo `formato` e `reiniezione`.
- **Checkpoint:** la modalità si salva in vl_config.json (`aux_reinjection`); un vl_config.json senza il campo è della
  somma diretta, quindi i checkpoint precedenti si rileggono come prima. load_adapter rifiuta una modalità diversa; i
  pesi iniziali (check_block=False) ne sono esenti, e verifica_inizializzazione ammette una modalità diversa solo con la
  seconda matrice e il bias d'uscita di ogni ramo reiniettato a zero.
- **Fusione all'ingresso, principale, MUDD, xSA, value embeddings:** invariati.
- **Conseguenza da registrare, non da correggere:** con la scala anche il gradiente che arriva al ramo è moltiplicato per
  `scala` (RMS dello stato circa 29, 360 e 2.890 dopo i blocchi 0, 1 e 2 nella diagnosi 32131) ed entra nel clipping globale a norma 1,0. Il
  collaudo registra per passo norma globale, fattore di clipping e gradiente del principale, accanto a quelli del 32113.

### 21.2 Condizioni riprodotte

Pesi iniziali del 32112 (`outputs/f1-architetture-2/iniziale/{C,F}`); C con principale 24 e ausiliari 8 e 16 dopo i
blocchi 0 e 1, F con principale 26 e ausiliari 8, 16 e 24 dopo i blocchi 0, 1 e 2; gli stessi 12 minibatch del 32113
(192 esempi nello stesso ordine, consumati.tsv), schedule sui 3.605 passi, NorMuon sulle matrici e AdamW su bias,
delimitatori, γ e β; LayerNorm affini per patch prima del 2×2; SigLIP2 e proiettori in FP32, Violetto in BF16; encoder e
decoder congelati; MUDD e xSA nativi. Riferimenti a somma diretta: checkpoint e registri del 32113, NLL del 32131.

### 21.3 Controlli

- **Test CPU** (`tests/test_f1_reiniezione_rms.py`, modelli piccoli veri): formula contro un calcolo indipendente, scala
  per token, un solo arrotondamento, r = 0 senza effetto; gradienti (identità su h, scala su r, anche in bf16); maschera
  delle posizioni immagine con griglia rettangolare, padding e due immagini, e una manomissione che la prova vede;
  passo zero uguale bit per bit alla somma diretta; gradiente della seconda matrice = Σ scala · g · aᵀ; cache contro
  forward con residui non nulli; ricarica e rifiuti; formato F1/5; regola; collaudo, diagnosi e confronto finti.
- **Collaudo GPU** (`scripts/f1_reiniezione_rms.py collaudo`, per C e F): config e pesi iniziali con gli sha256 del
  32112 e del 32113; lotti uguali a consumati.tsv del 32113 prima e dopo i passi; passo zero uguale bit per bit alla
  somma diretta (logit in valutazione e in addestramento, embedding, x0, uscite dei blocchi, tap del MUDD); formula sul
  modello vero con residui non nulli; perturbazione di un ramo alla volta; solo testo; cache; 12 passi con impronta
  iniziale uguale al file, una reiniezione per passo e blocco, gradienti e aggiornamenti dei rami attesi, loss e
  gradiente del principale al passo 0 uguali al 32113 (tolleranze relative 10⁻⁶ sulla loss e 5·10⁻³ sul gradiente: fra
  i job 32110 e 32113 la loss del passo 0 è uguale bit per bit, il gradiente del principale varia fino a 6,4·10⁻⁴ per il
  backward non deterministico su GPU); impronte dei moduli congelati uguali
  al 32113 e invariate; checkpoint del passo 12 con la modalità e gli stessi logit dopo la ricarica; rifiuto incrociato
  dei checkpoint fra le due modalità; costo (secondi per passo, memoria, prefill sugli stessi ingressi del 32113).
- **Diagnosi** (`scripts/f1_architetture_diagnosi.py diagnosi --serie f1-architetture-2-rms`): lo stesso percorso CPU
  del 32131 (eval(), batch 1, forward completo senza cache, risposta di riferimento fissa) sui due checkpoint nuovi e
  sui 40 esempi registrati (`config/diagnosi/f1-architetture-2-rami-campione.json`, `fede23cf…`): tutti accesi,
  ripetizione, un ramo spento alla volta, tutti spenti. Per punto di reiniezione: RMS dello stato, del ramo grezzo e
  dell'aggiornamento dopo la scala, frazione di elementi cambiati dopo la scrittura bf16, quota scritta rispetto
  all'aggiornamento riscalato. Nello stesso job la NLL a tutti i rami accesi dei checkpoint del 32113 si riottiene
  (`--riproduci-diretto`), come controllo della NLL del 32131.

### 21.4 Regola registrata (proposta da Davide, registrata prima dei job)

- **Misura:** per C e F separatamente, per ogni esempio d = NLL_diretta − NLL_RMS, con tutti i rami accesi. NLL = media
  dei −log p sui token della risposta, EOS incluso; NLL_diretta = `condizioni.ripetizione.loss_rif` di esempi.jsonl del
  32131, NLL_RMS lo stesso campo della diagnosi nuova. Abbinamento per variante, pacchetto e ID, con stesso strato e
  stessi token. Peso uguale per i 40 esempi. d > 0 favorisce il riscalamento.
- **Statistiche:** media, mediana, conteggi per segno; intervallo bootstrap appaiato al 95% della media (percentile),
  ricampionando gli esempi entro i 12 strati originali del campione, 100.000 ricampionamenti, seme 20261205
  (`numpy.random.default_rng`, un generatore nuovo per variante; `f1_reiniezione_rms.bootstrap_stratificato`).
- **Decisione per variante:**
  - intervallo interamente sopra zero e controlli tecnici superati: raccomandare RMS;
  - intervallo interamente sotto zero: raccomandare la somma diretta;
  - intervallo che include zero: esito inconcludente.
- **Controlli tecnici della variante:** collaudo RMS conforme per la variante (compresi i controlli comuni), diagnosi
  RMS e diagnosi 32131 conformi sullo stesso campione, diagnosi eseguita sul checkpoint del collaudo, abbinamento
  completo, NLL diretta riottenuta entro 10⁻³ da quella del 32131.
- **Portata:** la regola riguarda questi checkpoint al passo 12; l'intervallo descrive la variabilità fra esempi con un
  solo seme di training, non quella fra semi né l'esito dei run completi.
- **Descrittive, fuori dalla regola:** effetto dello spegnimento entro ciascun checkpoint (quanto si appoggia agli
  ausiliari), misure nel punto della somma, gradienti e clipping, d con la NLL diretta riottenuta nello stesso job.

### 21.5 Job

1. CPU: test nuovi e regressioni dei moduli toccati (`slurm/f1_reiniezione_rms_test.sbatch`).
2. GPU, `afterok` dal primo: collaudo di C e F (`slurm/f1_reiniezione_rms_collaudo.sbatch`)
   -> `outputs/f1-architetture-2-rms/collaudo-<job>`.
3. CPU, `afterok` dal secondo: diagnosi e confronto (`slurm/f1_reiniezione_rms_diagnosi.sbatch <job del collaudo>`)
   -> `outputs/f1-architetture-2-rms/diagnosi-<job>` e `confronto-<job>`.

### 21.6 Esito (job 32144-32146, commit `f72bbec`)

Rapporto sul Mac: `rapporti/f1-reiniezione-rms-32144-32146/`.

- **Test** (32144, CPU, 21 min 39 s): 637 controlli in 11 file, nessuno fallito.
- **Collaudo GPU** (32145, H100 NVL, 2 min 56 s): 60 controlli su 60.
  - Pesi iniziali, config, lotti, ordine effettivo e impronte dei congelati uguali al 32112 e al 32113.
  - Passo zero uguale bit per bit alla somma diretta; loss del passo 0 uguale bit per bit al 32113, gradiente del
    principale entro 2,1·10⁻⁴ relativo.
  - Formula verificata sul modello vero; checkpoint del passo 12 ricaricato con gli stessi logit; rifiuto incrociato.
  - Gradiente che arriva ai rami circa 30, 370 e 2.970 volte quello della somma diretta al passo 0 (rami dopo i
    blocchi 0, 1 e 2);
    fattore di clipping quasi invariato (0,0277 in entrambe al passo 0 in C), perché la norma globale è dominata dal
    principale.
  - Costo: 1,00 e 1,02 s per passo (C, F) contro 1,04 e 1,10 del 32113, su un'altra H100 NVL; memoria invariata,
    prefill entro il 3,1%.
- **Diagnosi** (32146, CPU, 30 min 27 s): 18 controlli su 18; ripetizione identica in tutti gli esempi; NLL diretta
  riottenuta identica a quella del 32131 in 40/40 esempi per variante.
  - Nel punto della somma il ramo grezzo resta a RMS circa 0,003; l'aggiornamento riscalato vale 0,09, 1,12-1,13 e
    9,3 (blocchi 0, 1, 2), cioè lo 0,31-0,32% dello stato. Dopo la scrittura bf16 cambia il 53-55% degli elementi
    (contro 2,4%, 0,2% e 0,024% con la somma diretta) e la quota scritta è 1,04-1,05 dell'aggiornamento.
  - Spegnendo tutti i rami la loss peggiora in 33/40 esempi in C (Δ medio +0,089) e 27/40 in F (+0,054); l'effetto di
    tutti spenti è circa la somma di quelli dei singoli rami. Con la somma diretta: 18/40 e 22/40, senza verso.
- **Regola registrata (§21.4):**

  | Variante | d medio | Mediana | Positivi / negativi | IC95 bootstrap stratificato | Decisione |
  | --- | --- | --- | --- | --- | --- |
  | C | +0,0716 | +0,0481 | 33 / 7 | [+0,0383; +0,1049] | RMS |
  | F | +0,0444 | +0,0362 | 26 / 14 | [+0,0156; +0,0733] | RMS |

- **Descrittive, fuori dalla regola:**
  - L'esempio più influente (TPJ3J, geometria/shapes) pesa il 17-18% della somma dei moduli di d; senza di lui
    l'intervallo resta sopra zero (C [+0,026; +0,083], F [+0,008; +0,049]).
  - Sui 4 PlotQA esterni d è negativo (C −0,039, 2 positivi; F −0,078, nessun positivo).
  - Sugli stessi lotti di training la loss dei passi 6-11 è più bassa con la reiniezione riscalata (in media −0,046 in
    C e −0,063 in F).
- **Portata:** checkpoint del passo 12, un seme di training, 40 esempi di sviluppo. «Spegnere fa male» dice che il
  checkpoint si appoggia ai rami, non che portino informazione visiva in più rispetto a uno spostamento appreso.
  I training completi di C ed F con la reiniezione riscalata richiedono il via libera di Davide.

## 22. Sei training completi A-F (incarico di Davide del 2026-12-05)

Davide autorizza i sei training completi, le valutazioni e una raccomandazione motivata: come collegare SigLIP2 a
Violetto per ottenere risposte matematiche corrette con una buona latenza. Stima precedente: circa 9,6 ore H100 NVL per
i sei run, oltre alle code. Criterio, digest delle config e calcolo del punteggio sono registrati in questo commit,
prima del primo lancio, in `src/limite_vl/f1_selezione.py` (`CRITERIO`, `LATENZA`).

### 22.1 Varianti

Blocchi indicizzati da zero. Pesi iniziali del job 32112 in `outputs/f1-architetture-2/iniziale/<X>`.

| Variante | Config (`config/runs/`) | sha256 della config | Principale | Rami | Somma | Pesi iniziali |
| --- | --- | --- | --- | --- | --- | --- |
| A | `f1-architetture-2-A.json` | `9f78c69d…` | 24 | nessuno | – | `6da17096…` |
| B | `f1-architetture-2-B.json` | `96a194f5…` | 24 | 8, 16 fusi all'ingresso | diretta | `5f357725…` |
| C | `f1-architetture-2-rms-C.json` | `4825817e…` | 24 | 8, 16 dopo i blocchi 0, 1 del decoder | `h + rms(h).detach() · r` | `5f357725…` |
| D | `f1-architetture-2-D.json` | `75b488c4…` | 26 | nessuno | – | `6da17096…` |
| E | `f1-architetture-2-E.json` | `0e5c3157…` | 26 | 8, 16, 24 fusi all'ingresso | diretta | `84b3c1b1…` |
| F | `f1-architetture-2-rms-F.json` | `ef4527a3…` | 26 | 8, 16, 24 dopo i blocchi 0, 1, 2 | `h + rms(h).detach() · r` | `84b3c1b1…` |

Gli sha256 completi sono in `f1_selezione.CONFIG_SHA256` e `INIZIALE_SHA256`. Le config differiscono solo nei campi
dell'architettura (`formato`, `vision_feature_block`, `rami_ausiliari`, `reiniezione`, `inizializzazione`, elenco dei
tensori NorMuon). B-C ed E-F cambiano insieme sede e scala dell'iniezione. Fra le famiglie multilivello 24 e 26 cambia
anche il numero dei rami.

### 22.2 Ricetta comune

- **Dati:** `data/f1/mm-1` del job 32093 (`ordine.tsv` con lo sha256 del manifest) e `data/pilota-1/insiemi-1` per il
  pilota.
- **Ordine e passi:** le stesse 57.676 esposizioni nello stesso ordine in ogni run: un'epoca, batch 16, 3.605 passi,
  seme 0.
- **Ottimizzazione:** risoluzione nativa, scheduler coseno con 100 passi di warmup, NorMuon (lr 0,012) sulle matrici,
  AdamW (lr 0,001, senza weight decay) su bias, delimitatori, γ e β, clipping 1,0.
- **Precisione e moduli:** SigLIP2 e proiettori in FP32, Violetto in BF16, encoder e decoder congelati, LayerNorm affine
  per patch prima del 2×2, MUDD e xSA nativi.
- **Ogni run** parte dal passo zero coi pesi iniziali della sua variante (sha256 e impronta verificati all'avvio). I
  checkpoint del passo 12 dei collaudi documentano solo i collaudi.
- **Predizioni:** greedy a batch 1, al più 32 token, ai passi 500, 2.000 e 3.605. Il riservato resta chiuso durante
  tutta la selezione.
- **Dopo la scelta:** le prove BF16 sull'encoder e poi sui proiettori.

### 22.3 Punteggio registrato

Si sceglie sulle risposte del checkpoint finale (passo 3.605). I passi 500 e 2.000 descrivono l'andamento.

- **Primario:** 25% a ciascuna famiglia.
  - **Geometria:** media dei sei tassi di coppie con entrambe le risposte corrette: quadrant, coords e intersections del
    pilota (150 coppie ciascuno) e i tre compiti delle lettere scambiate (coord/quadrant, coord/pair_lr, coord/pair_ud,
    30 coppie ciascuno).
  - **Grafici, formule, pagine:** entro famiglia e stile, la media delle accuratezze dei compiti presenti nello stile.
    Poi 0,5 per gli stili noti (`mm-sviluppo`) e 0,5 per lo stile nuovo (`mm-sviluppo-stile-nuovo`).
- **Sensibilità:** la stessa graduatoria coi pesi delle esposizioni di training (60/15/15/10).
- **A parte, fuori dal primario:**
  - PlotQA (64) e UniMER (60) del supplemento 32090, coi correttori collaudati;
  - i 31 compiti dello sviluppo v4 e l'elenco delle lettere, con insieme corretto e ordine esatto distinti;
  - denominatori e coppie interamente corrette dei pacchetti multimodali;
  - controllo visivo delle coppie a domanda identica: quota di cambi e immagine scambiata ricavata (risposta dell'altra
    variante giudicata col proprio gold), per pilota, lettere e coppie multimodali;
  - diagnosi sul training: i 106 esempi con immagine e domanda viste, dal TSV del 32109
    (`outputs/f1-mm-1/verifiche-32109/campione/campione.tsv`, sha256 `8c1ee679…`), contro gli altri 80.
- **Stime puntuali** in frazioni esatte: il confronto coi margini non dipende dagli arrotondamenti.

### 22.4 Regola di scelta

1. **Riferimento:** la variante col punteggio primario maggiore. A parità esatta, meno parametri visivi attivi, poi la
   lettera.
2. **Ammesse:** primario non più di 3 punti sotto il riferimento e, in ciascuna famiglia, non più di 5 punti sotto il
   riferimento. Gli estremi sono inclusi.
3. **Latenza:** fra le ammesse vince la latenza fino al primo token (TTFT) più bassa.
4. **Parità di latenza:** le ammesse con |TTFT − TTFT_min| ≤ massimo fra le due variabilità (§22.5) sono alla pari. Fra
   queste: meno parametri visivi attivi, poi primario maggiore.
5. **Parametri visivi attivi:** quelli di SigLIP2 eseguiti (embedding, blocchi 0..principale, post_layernorm; la testa
   non si esegue) più tutti quelli dell'adapter (proiettori con γ e β, rami, delimitatori). Si contano con hook sui
   moduli eseguiti in un forward.
6. **Finaliste vicine:** se questo unico seme lascia due finaliste vicine, il rapporto indica quale raccomanda la regola
   e quale verifica futura chiarirebbe il dubbio.

### 22.5 Latenza: ingressi e metodo (registrati prima dei run)

- **Ingressi:** i 40 esempi del campione registrato `config/diagnosi/f1-architetture-2-rami-campione.json` (job 32127,
  sha256 `fede23cf…`). Comprendono:
  - geometria v4, 2 per famiglia;
  - grafici, formule e pagine, 4 per stile noto e 4 per stile nuovo;
  - 4 PlotQA, compresi i due grafici da 40×76 patch;
  - 4 UniMER.
  PNG e domande vengono dai pacchetti di `data/f1/mm-1`, con gli sha256 controllati.
- **Modelli:** i sei checkpoint finali caricati insieme nello stesso job, sulla stessa H100 fisica, a batch 1 senza
  padding.
- **Misure:**
  - **TTFT:** dal PNG in memoria e dal testo della domanda al primo token greedy sulla CPU. Comprende processore
    (decodifica, patch, token col prefill del contratto), copia sulla GPU, forward con la cache (encoder fino al
    principale, proiettori, rami, decoder), logit dell'ultima posizione, argmax e `.item()`.
  - **Prefill:** dal lotto già sulla GPU alla fine del forward con la cache e dei logit, con sincronizzazione ai due
    estremi.
- **Ripetizioni:**
  - 3 misure di riscaldamento per ingresso e variante;
  - 5 giri; nel giro k le varianti nell'ordine A-F ruotato di k posizioni;
  - dentro la variante, ogni ingresso ripetuto 5 volte di fila.
- **Sintesi:** per variante e giro, la media sui 40 ingressi della mediana delle ripetizioni. Latenza = mediana dei
  giri, variabilità = massimo − minimo dei giri. Si riportano anche i valori per famiglia degli ingressi.
- **Controllo:** il primo token misurato coincide con quello di `generate()` con un token nuovo su ogni ingresso. È
  ammesso un disaccordo solo come quasi-pareggio bf16, con distanza fra i primi due logit ≤ 0,125, riportato.
- **Script:** `scripts/f1_architetture_latenza.py`, `slurm/f1_architetture_latenza.sbatch finale`. La modalità
  `collaudo` (`--prova`, 1 giro) prova lo script sui checkpoint del passo 12 e non è accettata dal punteggio.

### 22.6 Statistica

- **Differenze appaiate** al passo 3.605 per ogni punteggio, nei confronti B-A, C-A, E-D, F-D, B-C, E-F e A-D.
- **Bootstrap a grappoli stratificato:** entro ogni componente (compito e pacchetto, quindi stile) si ricampionano con
  reinserimento le unità intere:
  - la coppia nel pilota e nelle lettere;
  - l'istanza, con tutte le sue domande, nei pacchetti multimodali;
  - l'esempio nel supplemento.
- **Indici:** gli stessi per tutte le varianti; 10.000 repliche, `numpy.random.default_rng(20261206)`.
- **Intervalli:** IC95 percentile. Si riportano anche gli IC95 di ciascuna variante e la quota di repliche con
  differenza positiva.

### 22.7 Controlli di validità del punteggio

Il punteggio non decide se fallisce uno di questi controlli:
- config del run uguale al file registrato (sha256);
- tentativo completato al passo 3.605;
- ID completi una volta per pacchetto ai passi 500, 2.000 e 3.605;
- `consumati.tsv` uguale a `ordine.tsv` e sequenza uguale nei sei run;
- pesi iniziali verificati al passo 0;
- moduli congelati identici in ogni tentativo, con impronte uguali nei sei run;
- architettura nel `vl_config.json` finale;
- config diverse solo nei campi dell'architettura;
- stesso commit nei sei run;
- latenza conforme sugli stessi checkpoint finali (sha256) e su una sola GPU.

La verifica CPU prima dei run, che fa da porta dei run GPU, controlla:
- variante, config e pesi iniziali su disco;
- mix, ordine e lotti del trainer;
- ID degli ingressi uguali alle chiavi in ogni pacchetto valutato;
- struttura dei componenti;
- TSV del 32109;
- ingressi della latenza;
- il caso a esito noto: predizioni dalle chiavi vere con errori scelti, punteggi esatti attesi e scelta attesa in due
  scenari di latenza.

### 22.8 Job e ripresa

1. **CPU:** test e verifica (`slurm/f1_architetture_verifica_cpu.sbatch`) -> `outputs/f1-architetture-2/verifica-<job>`.
2. **GPU, prova breve dello script della latenza** sui checkpoint del passo 12 (`slurm/f1_architetture_latenza.sbatch
   collaudo`). Prima della catena, perché i job leggono il codice del clone al momento dell'esecuzione: durante i run il
   clone sul cluster non si aggiorna.
3. **GPU, sei run** in ordine A, B, C, D, E, F, una GPU per volta (`slurm/f1_architetture_run.sbatch <X>` ->
   `outputs/f1-architetture-2/run/<X>`). Il primo ha `afterok` dalla verifica, gli altri anche `afterany` dal
   precedente; `--kill-on-invalid-dep=yes`.
4. **GPU, latenza** sui sei checkpoint finali (`afterok` dai sei run).
5. **CPU, punteggio** (`slurm/f1_architetture_punteggio_cpu.sbatch <latenza.json>`, `afterok` dai run e dalla latenza)
   -> `outputs/f1-architetture-2/punteggio-<job>`.

Un'interruzione recuperabile non cancella il tentativo: si rilancia la stessa variante con lo stesso launcher, che
riprende dall'ultimo checkpoint valido (`--riprendi`, stessa config) e completa le predizioni mancanti. Il punteggio
verifica i registri di tutti i tentativi.

### 22.9 Rettifiche al rapporto 32146

Il rapporto `rapporti/f1-reiniezione-rms-32144-32146/` contiene tre affermazioni inesatte; quando lo si cita valgono
queste correzioni:
1. **Ottimizzatore della prima matrice:** `fc1.weight` dei rami è nel gruppo NorMuon, non in AdamW. La spiegazione con
   l'epsilon di AdamW («γ, β e prima matrice dei rami profondi») vale per γ e β, non per `fc1.weight`.
2. **Bias riscalato:** il bias d'uscita di un ramo, moltiplicato per rms(h), ha la stessa direzione in ogni posizione
   immagine ma un'ampiezza che dipende dal token. Non è uno spostamento uguale per ogni posizione.
3. **Strati negativi:** PlotQA non è l'unico strato con media negativa in entrambe le varianti. Anche geometria/function
   lo è: C −0,001, F −0,060.

### 22.10 Esito (job 32162-32171)

Catena eseguita sul commit `5e977c3`, sempre sulla stessa H100 NVL fisica (uuid `23fa2f27…`). Rapporto completo in
`rapporti/f1-architetture-run-32162-32171/` sul Mac.
- **Job:** verifica CPU 32162 (58/58); prova della latenza 32163, conforme e non usata per la scelta; run A-F
  32164-32169, ciascuno in un tentativo, completi al passo 3.605 (1 h 35 min - 1 h 40 min, 9,72 ore GPU in tutto);
  latenza 32170, conforme; punteggio 32171, valido (59/59).
- **Validità:** stessa sequenza di esposizioni nei sei run (`19c2d850…`), pesi iniziali verificati, congelati identici
  (vision `0e5fa9b6…`, language_model `22a99dc3…`). Lo stato «dirty» registrato nei job viene solo dalle righe aggiunte
  a `runs/ledger.tsv` sul cluster, verificato col `diff_sha256`.

| Variante | Primario | Geometria | Grafici | Formule | Pagine | Sensibilità | TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 54,49 | 83,00 | 29,80 | 92,67 | 12,49 | 69,42 | 69,47 |
| B | 55,60 | 88,56 | 30,06 | 94,12 | 9,66 | 72,73 | 70,65 |
| C | 59,08 | 95,11 | 29,91 | 95,86 | 15,45 | 77,48 | 71,16 |
| D | 54,27 | 85,44 | 26,89 | 89,52 | 15,24 | 70,25 | 72,51 |
| E | 57,62 | 88,56 | 31,97 | 93,61 | 16,35 | 73,61 | 73,64 |
| F | 59,50 | 89,56 | 32,33 | 93,83 | 22,29 | 74,89 | 74,22 |

- **Regola registrata: F.** È il riferimento ed è l'unica ammessa. C è entro 3 punti nel primario (−0,42) ma 6,84
  sotto F nelle pagine; E è 5,94 sotto nelle pagine; A, B e D sono oltre −3 nel primario.
- **Finaliste vicine F e C.** F − C: primario +0,4 [−1,3; +2,2], geometria −5,6 [−7,4; −3,7], pagine +6,8
  [+2,9; +10,9], sensibilità −2,6 [−4,0; −1,2]. C è più veloce di 3,06 ms, oltre la variabilità delle misure (0,92 ms),
  e ha 38 M parametri visivi attivi in meno: se fosse ammessa la regola sceglierebbe C. Verifica proposta: un secondo
  seme di C e F (circa 3,3 ore H100) e uno sviluppo delle pagine più grande.
- **Confronti principali** (primario): B − A +1,1 [−0,8; +2,9], C − A +4,6 [+2,7; +6,4], E − D +3,3 [+1,6; +5,2],
  F − D +5,2 [+3,4; +7,1], B − C −3,5 [−5,1; −1,8], E − F −1,9 [−3,7; −0,1], A − D +0,2 [−1,6; +2,0]. B − C ed E − F
  cambiano insieme sede e scala dell'iniezione; fra le famiglie 24 e 26 cambia anche il numero dei rami.
- **Riferimenti esterni:** PlotQA 0-2 su 64 e UniMER 0-1 su 60 per tutte le varianti, per risposte sbagliate e non per
  il correttore.
- **Decisione:** spetta a Davide, fra F secondo la regola e un secondo seme di C e F prima di fissare l'architettura.
  Il riservato resta chiuso.

## 23. Norm dei rami DeepStack dopo il 2×2 in C e F (incarico di Davide del 2026-12-05)

Davide fissa un nuovo default per i rami ausiliari: la norm si applica dopo il raggruppamento 2×2. Chiede un collaudo
GPU e, se il collaudo è conforme, i due training completi di C ed F con la ricetta del §22.2, la valutazione e il
rapporto. Fuori dall'incarico: il riservato, le prove BF16 di encoder e proiettori e un secondo seme. Varianti,
riferimenti storici, confronti e regola sono registrati prima del collaudo e dei run in `src/limite_vl/f1_selezione_3.py`
(`CRITERIO`, `LATENZA`).

### 23.1 Modifica

- **Rami ausiliari** (`norma_rami` "post-shuffle", default nuovo):
  1. le quattro patch di ogni blocco 2×2 si concatenano nell'ordine del proiettore (righe);
  2. una LayerNorm affine standard sui 4.608 canali del vettore concatenato (eps 10⁻⁶, varianza distorta), con γ e β
     propri di 4.608 elementi per ramo (`aux_projectors.<b>.block_norm`);
  3. poi l'MLP 4.608 → 1.280 → 1.280, con la seconda matrice a zero all'inizio.
- **Principale:** invariato, LayerNorm affine per patch (`LayerNorm(1152)`, γ e β di 1.152 elementi) prima del 2×2.
- **Reiniezione:** invariata, `h + rms(h).detach() · r` con RMS e somma in FP32 (§21.1).
- **Fuori dai rami:** fusione all'ingresso, MUDD, xSA e value embeddings invariati.
- **Ordine esplicito:**
  - `VLConfig.aux_norm_order` ("pre-shuffle" | "post-shuffle"), salvato in `vl_config.json`. Un `vl_config.json` senza
    il campo vale "pre-shuffle", quindi i checkpoint storici si rileggono col comportamento originale.
  - Con rami, `load_adapter` rifiuta un ordine diverso da quello del modello prima di toccare i pesi, anche coi pesi
    iniziali (`check_block=False`). I nomi dei tensori sono diversi (`norm` contro `block_norm`).
  - Trainer `limite-vl-f1/6`: F1/5 più il campo obbligatorio `norma_rami`. I formati fino a F1/5 valgono
    "pre-shuffle".
- **Uscite:** directory nuove sotto `outputs/f1-architetture-3/`.
- **Ottimizzatori:** γ e β di `block_norm` stanno con quelli del principale in AdamW senza weight decay; le matrici
  dei rami restano in NorMuon.

### 23.2 Varianti e pesi iniziali

| Variante | Config (`config/runs/`) | sha256 della config | Principale | Rami | Somma | γ e β per ramo | Pesi iniziali |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C3 | `f1-architetture-3-C.json` | `77482bbc…` | 24 | 8, 16 dopo i blocchi 0, 1 del decoder | RMS | 4.608 dopo il 2×2 | `3fe9a1ae…` |
| F3 | `f1-architetture-3-F.json` | `fe46699c…` | 26 | 8, 16, 24 dopo i blocchi 0, 1, 2 | RMS | 4.608 dopo il 2×2 | `a9fd68c6…` |
| C2 | `f1-architetture-2-rms-C.json` (run 32166) | `4825817e…` | 24 | come C3 | RMS | 1.152 per patch | `5f357725…` |
| F2 | `f1-architetture-2-rms-F.json` (run 32169) | `ef4527a3…` | 26 | come F3 | RMS | 1.152 per patch | `84b3c1b1…` |

- **Config nuove:** uguali alle storiche della stessa variante salvo `formato`, `norma_rami` e `inizializzazione`.
- **Pesi iniziali** (`scripts/f1_architetture_3.py inizializza`): partono dai pesi del passo zero del 32112
  (`outputs/f1-architetture-2/iniziale/<X>`).
  - Ogni tensore compatibile (principale, matrici e bias dei rami, delimitatori) è copiato e verificato col digest di
    dtype, forma e byte.
  - γ e β per patch dei rami (1.152 elementi, che valgono 1 e 0) sono tolti; `block_norm` è nuovo, con γ = 1 e β = 0
    di 4.608 elementi in float32.
  - Con la seconda matrice dei rami a zero, al passo zero le nuove varianti coincidono bit per bit con le storiche.
- **Parametri visivi attivi attesi:** C3 412.349.520 (+13.824 rispetto a C2), F3 450.376.944 (+20.736 rispetto a F2).
- **Registrazione:** gli sha256 completi delle config e dei pesi iniziali sono in `f1_selezione_3.CONFIG_SHA256` e
  `INIZIALE_SHA256`, registrati dopo la preparazione CPU e prima della verifica, del collaudo e dei run.
- **Preparazione 32191** (commit `f45a5e0`, CPU, 27 min, conforme; `rapporti/f1-architetture-3-prep-32191/` sul Mac):
  - i 13 file di test superati;
  - pesi iniziali 22/22 controlli: tensori compatibili copiati col digest del 32112 (15 in C, 19 in F), tolta solo
    la norm per patch dei rami (che valeva 1 e 0), aggiunti solo γ = 1 e β = 0 di `block_norm` da 4.608 elementi;
  - principale invariato, `vl_config.json` diverso dal 32112 solo in reiniezione e ordine della norm, verifica del
    trainer superata;
  - file in sola lettura. Lo stato «dirty» del job viene solo dalla riga `submitted` del ledger (`diff_sha256`
    `a6e0516c…` ricostruito sul Mac).

### 23.3 Collaudo GPU (`scripts/f1_architetture_3.py collaudo`, per C e F)

- **Ingressi registrati:**
  - config e pesi iniziali con gli sha256 registrati;
  - tensori compatibili uguali ai pesi del 32112, `block_norm` 1 e 0;
  - ordine intero del mix uguale ai consumati dei run 32166 e 32169;
  - ingressi diagnostici uguali al collaudo RMS 32145;
  - impronte dei congelati uguali ai run storici.
- **Quattro patch distinguibili** (`prova_quattro_patch`, seme 20261205):
  - l'ingresso della prima matrice di ogni ramo si confronta con un calcolo indipendente in float64 (indici del
    blocco 2×2 calcolati a parte, LayerNorm congiunta sui 4·C canali), su una griglia 2×2 e su una 4×6 con padding;
  - due casi: i γ e β del modulo e γ e β casuali (seme 20261206);
  - le alternative (norm per patch, ordine per colonne, nessuna norm) devono distare almeno 0,1, così la prova
    distingue ordine spaziale e normalizzazione congiunta;
  - il principale si controlla contro il calcolo per patch.
- **Percorso reale:** sulle feature vere di SigLIP2 (`hidden_states[k+1]`), l'ingresso di ogni ramo è uguale al calcolo
  congiunto. La reiniezione RMS è verificata sul modello vero in FP32, insieme alla perturbazione di ciascun ramo
  dopo il blocco assegnato, al solo testo uguale a Violetto e alla cache contro il forward.
- **Passo zero:** logit uguali bit per bit alla variante storica coi pesi del 32112.
- **12 passi del trainer** (stessi 192 esempi, schedule sui 3.605 passi):
  - ordine effettivo uguale ai primi 12 passi del run storico;
  - γ e β di `block_norm` in AdamW senza weight decay, aggiornati dal passo 1 e cambiati dopo 12 passi;
  - backbone congelati senza gradienti, encoder e decoder identici a fine collaudo;
  - loss e gradiente del principale al passo 0 uguali al run storico (tolleranze relative 10⁻⁶ e 5·10⁻³, §21.3);
  - quattro patch e percorso reale anche coi γ e β addestrati.
- **Checkpoint:**
  - quello del passo 12 registra "post-shuffle" e dà gli stessi logit dopo la ricarica;
  - rifiuti incrociati fra i due ordini prima di toccare i pesi;
  - checkpoint finali storici (32166, 32169) con lo sha256 registrato, ricaricati come "pre-shuffle" con l'ingresso
    per patch;
  - le prime 8 righe di quattro pacchetti (pilota, mm-sviluppo, stile nuovo, supplemento), rigenerate a batch 1,
    devono essere uguali alle predizioni registrate. Un disaccordo è ammesso solo come quasi-pareggio bf16 (distanza
    fra i primi due logit ≤ 0,125) nel primo token divergente.
- **Costo:** secondi per passo e memoria.

### 23.4 Training

Ricetta del §22.2 senza altre modifiche:
- le stesse 57.676 esposizioni nello stesso ordine, un'epoca, batch 16, 3.605 passi, seme 0;
- NorMuon (lr 0,012) sulle matrici e AdamW (lr 0,001, senza weight decay) su bias, delimitatori, γ e β;
- scheduler coseno con 100 passi di warmup, clipping 1,0;
- SigLIP2 e proiettori in FP32, Violetto in BF16, encoder e decoder congelati;
- predizioni greedy a batch 1, al più 32 token, ai passi 500, 2.000 e 3.605.

L'ordine effettivo si verifica da `consumati.tsv`: deve essere uguale a `ordine.tsv` e ai consumati dei run storici
(sha256 `026d2eda…`, sequenza `19c2d850…`).

### 23.5 Confronti e regola (registrati prima dei run)

- **Confronti al passo 3.605:**
  - C3 − C2 e F3 − F2: ciascuna variante contro il proprio riferimento storico;
  - F3 − C3: fra le due finaliste nuove;
  - F2 − C2 è descrittivo e deve riprodurre il §22.10.
- **Punteggi e statistica:**
  - primario e quattro famiglie del §22.3, con gli stessi ID, correttori e parametri di generazione;
  - IC95 appaiati col bootstrap a grappoli del §22.6 (10.000 repliche, `default_rng(20261206)`). Gli indici dipendono
    solo dai componenti, quindi le repliche di C2 e F2 sono quelle del 32171.
- **In evidenza:**
  - pagine: famiglia, due stili e sei componenti compito × stile;
  - coordinate: coppie `coords` del pilota, storicamente 123/150 in C e 89/150 in F.
  Per ogni componente si riportano conteggi, differenza, IC95 appaiato e IC95 del solo componente.
- **A parte:** PlotQA (64) e UniMER (60), con le uscite senza EOS che raggiungono il limite di 32 token; passi 500 e
  2.000; risultati per ID.
- **Regola del §22.4 fra C3 e F3:**
  - riferimento = primario maggiore;
  - l'altra è ammessa con primario al più 3 punti sotto e ogni famiglia al più 5 punti sotto (estremi inclusi);
  - fra le ammesse vince la TTFT più bassa;
  - entro la variabilità delle misure ripetute: meno parametri visivi attivi, poi primario maggiore.
- **Latenza** (`scripts/f1_architetture_3_latenza.py`): metodo del §22.5 sui due checkpoint finali nuovi, nello stesso
  job e sulla stessa H100. I finali storici C2 e F2 entrano nella stessa rotazione (C3, F3, C2, F2) solo come
  riferimento descrittivo. Il primo token di ogni misura cronometrata (l'argmax calcolato dentro il tempo misurato) deve
  coincidere con quello di `generate()`, salvo quasi-pareggi bf16 (≤ 0,125, distanza calcolata dopo la fine del tempo).
- **Validità del punteggio:**
  - config e pesi registrati, tentativo completato, valutazioni complete;
  - pesi verificati al passo 0, congelati identici con le impronte storiche;
  - ordine uguale a `ordine.tsv` e ai consumati storici;
  - architettura e norma nel `vl_config.json` finale, stesso commit nei due run;
  - storiche con predizioni, checkpoint e config registrati;
  - latenza conforme sugli stessi checkpoint (sha256);
  - 32171 riprodotto esattamente.

### 23.6 Job

1. **CPU, preparazione:** test (`tests/test_f1_architetture_3.py` e regressioni) e pesi iniziali
   (`slurm/f1_architetture_3_prep_cpu.sbatch`) -> `outputs/f1-architetture-3/iniziale`. Poi, sul Mac, config
   (`configura`) e sha256 registrati in un commit.
2. **CPU, verifica** (`slurm/f1_architetture_3_verifica_cpu.sbatch`):
   - config, pesi, mix, ordine e ID;
   - ingressi della latenza, predizioni e checkpoint storici;
   - 32171 riprodotto, regola su tre scenari noti.
3. **GPU, collaudo** (`slurm/f1_architetture_3_collaudo.sbatch`, `afterok` dalla verifica).
4. **GPU, run C poi F** (`slurm/f1_architetture_3_run.sbatch <X>` -> `outputs/f1-architetture-3/run/<X>`). Entrambi
   con `afterok` dal collaudo, F anche `afterany` da C; `--kill-on-invalid-dep=yes`. Durante la catena il clone sul
   cluster non si aggiorna.
5. **GPU, latenza** (`afterok` dai due run).
6. **CPU, punteggio** (`slurm/f1_architetture_3_punteggio_cpu.sbatch <latenza.json>`, `afterok` dalla latenza).

### 23.7 Portata

- **Un solo seme di training.**
- Il confronto con le storiche misura insieme due cambi: le statistiche di normalizzazione (per patch contro blocco
  2×2) e il passaggio a coefficienti affini distinti per posizione nel blocco.

### 23.8 Rettifica dopo la latenza 32196 (registrata prima della nuova misura)

- **Catena:**
  - verifica 32192 conforme (43/43), collaudo 32193 conforme (90/90);
  - run C 32194 (1 h 36 min) e F 32195 (1 h 39 min) conformi, in un tentativo ciascuno, sulla stessa H100 dei run
    storici (uuid `23fa2f27…`), con la sequenza `19c2d850…` e `consumati.tsv` uguale ai run storici (`026d2eda…`).
- **Latenza 32196 non conforme per un solo controllo:** «argmax cronometrato uguale al primo del topk», un controllo di
  coerenza aggiunto nello script e non registrato nel §23.5. Su un ingresso (C3, `supplemento-32090/XYTMW`) due token,
  785 e 1654, hanno lo stesso logit massimo in bf16 (distanza 0,0).
  - L'argmax cronometrato e `generate()` scelgono 785 in tutte le 25 misure.
  - `torch.topk` elenca per primo 1654, senza contraddire l'argmax.
  - I controlli registrati sono superati: token cronometrato uguale a `generate()` in 4.000 misure su 4.000, primo
    token del §22.5 uguale salvo questo pareggio esatto, misure complete, config e checkpoint registrati.
  - Il punteggio 32197 è stato cancellato da SLURM per la dipendenza.
- **Correzione dello script** (`scripts/f1_architetture_3_latenza.py`), senza cambiare metodo, ingressi, ordine e
  tempi:
  - il controllo diventa «argmax cronometrato fra i massimi dei logit»;
  - i pareggi esatti si riportano per variante;
  - il «secondo» candidato è il migliore diverso dal token cronometrato.
- **Nuova misura:** un nuovo job di latenza sugli stessi quattro checkpoint finali, poi il punteggio. Decide la nuova
  misura. Le misure del 32196 restano nel rapporto come riferimento: C3 70,76 ms, F3 73,80, C2 70,80, F2 73,92, ampiezze
  0,12-0,15 ms.

### 23.9 Esito (job 32191-32224)

Rapporto: `rapporti/f1-architetture-3-run-32191-32197/RAPPORTO.md` sul Mac, con risultati per ID e checksum.

- **Catena:**
  - preparazione 32191, verifica 32192 (43/43) e collaudo 32193 (90/90) conformi;
  - run 32194 (C3) e 32195 (F3) conformi;
  - latenza 32196 non conforme per il controllo rettificato nel §23.8 (punteggio 32197 cancellato);
  - nuova latenza 32223 conforme (20/20) sul commit `84693c7`, punteggio 32224 valido (33/33).
  - Tutti i job GPU sulla stessa H100 dei run storici; 3 h 34 min GPU in tutto, di cui 3 h 15 min per i due run.
- **Collaudo:**
  - l'ingresso della prima matrice dei rami è uguale al calcolo indipendente congiunto su quattro patch distinguibili
    (scarto ≤ 8,4·10⁻⁸; alternative per patch, per colonne o senza norm a 0,51-1,82);
  - passo zero uguale bit per bit alle storiche;
  - γ e β di `block_norm` aggiornati dal passo 1;
  - checkpoint storici ricaricati "pre-shuffle" con 32/32 predizioni rigenerate identiche per variante; rifiuti
    incrociati prima di toccare i pesi.
- **Punteggi al passo 3.605:**

  | Variante | Primario | Geometria | Grafici | Formule | Pagine | Coordinate | TTFT (ms) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | C3 | 60,06 | 94,89 | 31,11 | 96,71 | 17,55 | 122/150 | 71,41 |
  | F3 | 58,43 | 88,00 | 32,85 | 92,75 | 20,10 | 79/150 | 74,26 |
  | C2 (32166) | 59,08 | 95,11 | 29,91 | 95,86 | 15,45 | 123/150 | 71,25 |
  | F2 (32169) | 59,50 | 89,56 | 32,33 | 93,83 | 22,29 | 89/150 | 74,81 |

- **Differenze appaiate** (punti, IC95 del §22.6):

  | Confronto | Primario | Geometria | Grafici | Formule | Pagine |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | C3 − C2 | +0,98 [−0,55; +2,53] | −0,22 [−1,56; +1,22] | +1,20 [−3,10; +5,64] | +0,85 [−1,28; +3,08] | +2,10 [−1,54; +5,85] |
  | F3 − F2 | −1,08 [−2,88; +0,75] | −1,56 [−3,78; +0,56] | +0,52 [−3,89; +4,95] | −1,07 [−4,28; +2,07] | −2,19 [−6,49; +2,04] |
  | F3 − C3 | −1,64 [−3,17; −0,11] | −6,89 [−9,11; −5,00] | +1,75 [−1,77; +5,41] | −3,96 [−6,83; −1,47] | +2,55 [−1,01; +6,21] |

- **Regola del §22.4 fra C3 e F3: C3.**
  - C3 è il riferimento ed è l'unica ammessa: F3 ha il primario entro 3 punti ma la geometria 6,89 punti sotto, oltre 5.
  - C3 è anche più veloce di 2,85 ms (variabilità 0,53 ms) con 38.027.424 parametri visivi attivi in meno.
- **Rispetto ai riferimenti:** nessuna famiglia cambia in modo distinguibile da zero né in C né in F. Il cambio di
  scelta rispetto al §22.10 (F) viene dal vantaggio di F sulle pagine, sceso da +6,84 a +2,55, e dallo svantaggio in
  geometria, cresciuto da −5,56 a −6,89 (coordinate 79 contro 122).
- **PlotQA e UniMER:** 0/64 e 0/60 in C3, 2/64 e 1/60 in F3; uscite UniMER senza EOS al limite di 32 token 35 (C3) e 31
  (F3).
- **Finaliste vicine** (§22.4, punto 6): un solo seme, margine geometrico superato di 1,89 punti. La verifica che
  chiarirebbe il dubbio è un secondo seme di C3 e F3 (circa 3,3 ore H100) con uno sviluppo delle pagine più grande.
  Decide Davide.
- **Portata:** come nel §23.7.

## 24. Encoder SigLIP2 in BF16 sul checkpoint C3, sola inferenza (incarico di Davide del 2026-12-05)

Davide usa C3 come architettura di riferimento. Chiede se eseguire **il solo encoder SigLIP2 in BF16** sul checkpoint
già addestrato riduce il tempo al primo token e la memoria GPU, e quanto cambia la qualità delle risposte. Il confronto
è di sola inferenza, sullo sviluppo; il riservato resta chiuso. La precisione mista dei proiettori è una prova
successiva. Condizioni, controlli, misure e lettura sono registrati qui e in `src/limite_vl/f1_encoder_bf16.py`
(`CRITERIO`) prima di esaminare qualunque uscita BF16.

### 24.1 Checkpoint e condizioni

- **Checkpoint:** C3 al passo 3.605 (run 32194), `outputs/f1-architetture-3/run/C/checkpoint/passo-003605`, in sola
  lettura. Ogni job GPU controlla all'inizio e alla fine lo sha256 di `vl_adapter.safetensors`, `8b5e5c19…`.
- **Config:** quella registrata di C3 (`config/runs/f1-architetture-3-C.json`, `77482bbc…`). La condizione BF16 cambia
  soltanto `vision_precision`, in memoria (`E.config_condizione`); nessuna config nuova su disco.

| Condizione | `vision_precision` | Encoder (pesi, calcolo, `post_layernorm`) | TF32 nell'encoder |
| --- | --- | --- | --- |
| FP32 (riferimento) | `fp32` | float32 | spento |
| BF16 | `bf16` | bfloat16, ingresso dei pixel compreso | spento |

- **Comune alle due condizioni:**
  - stesso snapshot di SigLIP2 e di Violetto e stesso adapter;
  - principale 24, rami 8 e 16 reiniettati dopo i blocchi 0 e 1 del decoder;
  - feature in float32 al confine fra encoder e proiettori (§24.2); LayerNorm per patch del principale, `block_norm`
    dei rami, matrici e bias dei proiettori in FP32;
  - Violetto in BF16, RMS e somma della reiniezione in FP32;
  - attenzione `sdpa` nell'encoder e nel decoder, generazione greedy a batch 1 con al più 32 token, contratto della
    config.

### 24.2 Confine fra encoder e proiettori

- **Prima:** `fc1_input()` convertiva al dtype delle matrici dopo `shuffle()`, ma il principale applica la LayerNorm per
  patch dentro `shuffle()`. Con l'encoder in BF16 la norm del principale avrebbe ricevuto feature bf16 e restituito
  `F.layer_norm` arrotondata a bf16. I rami (`block_norm` dopo il 2×2) convertivano già prima della loro norm.
- **Ora** (`modeling._encode_groups`): le uscite dell'encoder passano in float32 subito dopo SigLIP2 e prima di
  qualunque proiettore, sia il principale (dopo la `post_layernorm`, che resta nell'encoder) sia i blocchi 8 e 16
  catturati.
  - Con l'encoder FP32 o TF32 `.float()` restituisce lo stesso tensore: il percorso storico non cambia.
  - Per i rami il percorso nuovo è uguale bit per bit al precedente anche in BF16.
  - Nessuna config registrata in `config/` usa `vision_precision` "bf16": la modifica tocca solo la condizione BF16
    di questa prova.
- **Test** (`tests/test_f1_encoder_bf16.py`, modelli piccoli): dtype e confine esatti nelle due condizioni; ingresso
  di fc1 entro 10⁻⁴ dal calcolo indipendente in float64. In BF16 il percorso precedente del principale si scosta dal
  float64 più di dieci volte tanto; `encode_visual` coincide coi proiettori applicati alle feature bf16 convertite.

### 24.3 Catena di job e controlli

1. **Verifica CPU** (`slurm/f1_encoder_bf16_verifica_cpu.sbatch`, porta della catena):
   - test del protocollo e dei moduli riusati;
   - adapter, config e predizioni archiviate del 32194 registrati;
   - ID degli ingressi uguali alle chiavi e all'archivio;
   - punteggio 32224 di C3 riprodotto esattamente dalle predizioni archiviate (punteggi, 27 componenti, 35 uscite
     UniMER al limite);
   - campione della latenza registrato e lettura su cinque scenari noti.
2. **Collaudo GPU** (`slurm/f1_encoder_bf16_collaudo.sbatch`, porta dei job GPU), con le due condizioni caricate
   insieme.
   - Sui 40 ingressi della latenza:
     - dtype effettivi dell'uscita dell'encoder e della `post_layernorm` (precisione della condizione);
     - ingresso, uscita di `F.layer_norm` e di γβ, `fc1` e uscita del principale e dei rami (float32);
     - confine esatto (ingresso del proiettore uguale bit per bit all'uscita dell'encoder convertita);
     - ingresso di fc1 contro il float64 entro 10⁻⁴, con lo scarto del percorso precedente per contrasto;
     - residui armati in float32 e somma della reiniezione uguale a bf16(h + rms(h)·r) calcolata a parte;
     - TF32 spento durante l'encoder, stessi ingressi nelle due condizioni.
   - Sui modelli: pesi dell'encoder interamente nella precisione della condizione, proiettori in float32, decoder in
     bf16, `sdpa`.
   - Pesi uguali fra le condizioni: stesso adapter e stesso decoder; encoder BF16 uguale all'FP32 arrotondato.
   - Riproduzione FP32 del campione fissato: le prime 8 righe di ciascuno dei sette pacchetti (56) uguali alle
     predizioni archiviate (testo, EOS, token), con disaccordi ammessi solo come quasi-pareggi ≤ 0,125 al primo token
     diverso.
   - Prova BF16 sulle stesse 56 righe; descrittivi: scarto FP32/BF16 (L2 relativo, coseno, massimo) di encoder,
     proiettori e logit, accordo sul primo token, kernel dell'attenzione dell'encoder.
3. **Inferenza GPU** (`slurm/f1_encoder_bf16_inferenza.sbatch`):
   - sette pacchetti di sviluppo in FP32 e in BF16, ordine delle condizioni alternato per pacchetto (`pilota-sviluppo`,
     `lettere-sviluppo`, `mm-sviluppo`, `mm-sviluppo-stile-nuovo`, `supplemento-32090`, `f1-sviluppo`,
     `elenco-sviluppo`; escluso il campione di training);
   - FP32 confrontate ID per ID con l'archivio, con la distanza dei logit al primo token diverso.
4. **Costi GPU** (`slurm/f1_encoder_bf16_costi.sbatch`, stessa H100 per memoria e latenza): memoria FP32 e poi BF16 in
   due processi nuovi, poi la latenza.
5. **Punteggio CPU** (`slurm/f1_encoder_bf16_punteggio_cpu.sbatch`).

Dipendenze: collaudo `afterok` sulla verifica; inferenza `afterok` sul collaudo; costi `afterok` sul collaudo e
`afterany` sull'inferenza; punteggio `afterok` su inferenza e costi; tutti con `--kill-on-invalid-dep=yes`. Uscite in
directory nuove sotto `outputs/f1-encoder-bf16/`. Durante la catena il clone sul cluster non si aggiorna.

### 24.4 Qualità

- **Riferimento FP32:** le predizioni FP32 rigenerate per intero nel job di inferenza, con lo stesso codice e nello
  stesso job delle BF16.
  - Se coincidono con l'archivio ID per ID, il riferimento è anche il 32224: primario 60,06, coordinate 122/150,
    PlotQA 0/64, UniMER 0/60.
  - Altrimenti si riportano i disaccordi con la distanza dei logit e il punteggio di entrambi.
- **Misure** (correttori, pesi, componenti e ID del 32224, §22.3):
  - primario, quattro famiglie, sensibilità 60/15/15/10 e conteggi per componente nelle due condizioni;
  - BF16 − FP32 con IC95 appaiati (bootstrap del §22.6, `S3.bootstrap_componenti`: 10.000 repliche,
    `default_rng(20261206)`), anche per componente e per stile;
  - coordinate del pilota: coppie risolte solo in FP32, solo in BF16, in entrambe e in nessuna;
  - PlotQA (64) e UniMER (60) a parte, con le uscite senza EOS al limite di 32 token;
  - descrittivi: sviluppo v4, elenco delle lettere, uscite uguali fra le condizioni per pacchetto, esempi che cambiano
    esito per compito, tempo di generazione per pacchetto.

### 24.5 Latenza e memoria

- **Latenza** (metodo del 32223, §22.5, `E.LATENZA`):
  - le due condizioni caricate insieme sulla stessa H100, 40 ingressi registrati (`fede23cf…`), batch 1;
  - 3 riscaldamenti, 5 giri con l'ordine FP32, BF16 ruotato di k nel giro k, 5 ripetizioni;
  - TTFT end-to-end e prefill, variabilità fra i giri, risultati per famiglia;
  - token cronometrato con `argmax` uguale a `generate()` salvo quasi-pareggi ≤ 0,125, argmax fra i massimi e
    pareggi esatti riportati;
  - descrittivo: tempo di encoder e proiettori per ingresso.
- **Memoria** (`E.MEMORIA`):
  - una sola configurazione residente alla volta, in un processo nuovo per condizione, sugli stessi 40 ingressi;
  - GiB allocati dopo il caricamento; picco allocato in inferenza (forward con la cache come la TTFT, poi
    `generate()` di al più 32 token), per ingresso e massimo;
  - memoria riservata dall'allocatore e memoria occupata sul dispositivo riportate a parte.

### 24.6 Lettura registrata

1. BF16 è **ammessa per la qualità** se il suo primario è al più 3 punti sotto FP32 e ogni famiglia al più 5 punti
   sotto (stime esatte, estremi inclusi), come nel §22.4 con FP32 come riferimento fisso.
2. BF16 è **più veloce** se TTFT_FP32 − TTFT_BF16 supera il massimo fra le due variabilità.
3. **Raccomandazione:** BF16 per l'inferenza di C3 se ammessa e più veloce, altrimenti FP32.
   - Memoria, tempo di generazione e IC95 si riportano e non cambiano la lettura.
   - Le differenze con IC95 lontano dallo zero si segnalano.
   - La decisione resta di Davide.

### 24.7 Esito (job 32236-32240)

Rapporto: `rapporti/f1-encoder-bf16-32236-32240/RAPPORTO.md` sul Mac, con predizioni per ID, misure grezze e checksum.

- **Catena** sul commit `e1e7416`, tutta conforme in un tentativo per job:
  - verifica 32236 (test, poi 21/21; 32224 riprodotto esattamente dalle predizioni archiviate);
  - collaudo 32237 (21/21), inferenza 32238 (23/23), costi 32239 (memoria 9/9 per condizione, latenza 15/15);
  - punteggio 32240 valido (30/30).
  - I tre job GPU sulla stessa H100 NVL (`55e37d33…`), diversa da quella dei run 32162-32224; 36 min GPU in tutto.
  - Albero sporco per le sole righe del ledger: i sette `diff_sha256` coincidono con `git diff HEAD` ricostruito.
- **Collaudo:**
  - FP32 riproduce l'archivio del 32194 nelle 56 righe del campione, senza quasi-pareggi;
  - con l'encoder BF16 l'ingresso di tutti i proiettori è float32 e uguale all'uscita dell'encoder convertita;
  - ingresso di fc1 entro 2,8·10⁻⁷ dal calcolo in float64 in entrambe le condizioni; il percorso precedente del
    principale in BF16 si scostava di 3,4·10⁻³, quello dei rami era già uguale (40/40);
  - con lo stesso `sdpa` PyTorch sceglie il kernel CUTLASS in FP32 e quello flash di cuDNN in BF16.
- **Riferimento FP32:** l'inferenza rigenera l'archivio in 5.166 righe su 5.166, quindi coincide col 32224.
- **Qualità** (punti, IC95 appaiati del §22.6):

  | | FP32 | BF16 | BF16 − FP32 |
  | --- | ---: | ---: | ---: |
  | Primario | 60,06 | 60,33 | +0,27 [−0,31; +0,84] |
  | Geometria | 94,89 | 95,22 | +0,33 [−0,22; +0,89] |
  | Grafici | 31,11 | 30,18 | −0,93 [−2,69; +0,57] |
  | Formule | 96,71 | 96,73 | +0,02 [−0,81; +0,89] |
  | Pagine | 17,55 | 19,19 | +1,65 [+0,57; +3,05] |
  | Coordinate (coppie) | 122/150 | 124/150 | solo FP32 1, solo BF16 3 |

  - Pagine: unico IC95 lontano dallo zero; 7 risposte corrette solo in BF16, nessuna solo in FP32.
  - Grafici: stile nuovo `serie` da 20/41 a 17/41, stili noti `valore` da 29 a 31 su 114.
  - PlotQA 0/64 e UniMER 0/60 in entrambe, 35 uscite UniMER al limite di 32 token in entrambe.
  - Uscite uguali fra le condizioni: 5.068 su 5.166.
- **Latenza** (32239, metodo del 32223): TTFT 70,29 ms (variabilità 0,70) in FP32 contro 43,90 (0,10) in BF16,
  −26,40 ms; prefill 67,27 contro 40,93; encoder e proiettori 34,70 contro 8,15 ms. Risparmio per famiglia da 1,9 ms
  (UniMER) a 97,8 ms (PlotQA). Token cronometrato uguale a `generate()` in 1.000/1.000 misure per condizione; nel
  controllo separato un pareggio esatto bf16 in FP32 (`supplemento-32090/XYTMW`), ammesso come nel §23.8.
- **Memoria** (32239, un processo per condizione), GiB: allocati dopo il caricamento 3,951 contro 3,179 (−0,771); picco
  allocato 4,173 contro 3,316 (−0,857); riservati dopo il caricamento 4,301 contro 3,344, picco riservato 4,635 contro
  3,568.
- **Lettura registrata (§24.6): BF16**, ammessa per la qualità e più veloce di 26,40 ms contro una soglia di 0,70 ms.
  Decide Davide.
- **Portata:** un checkpoint, il solo sviluppo, batch 1 (la dipendenza dell'encoder BF16 dalla composizione del batch,
  vista nel job 29445, non è misurata). Il risparmio di tempo comprende il cambio di kernel dell'attenzione. Restano la
  precisione mista dei proiettori, un controllo a batch maggiore di 1 e la conferma su grafici indipendenti.

## 25. Efficienza di C3 a parità di architettura, pesi e dati (incarico di Davide del 2026-12-06)

Davide chiede di migliorare l'efficienza di C3 senza cambiare architettura, pesi di partenza e dati, con due confronti
prioritari e una prova breve di batching. Il perimetro è lo sviluppo e i collaudi descritti qui; il riservato resta
chiuso e i checkpoint scientifici restano in sola lettura. Configurazioni, campioni, controlli, tolleranze e letture sono
registrati qui e in `src/limite_vl/f1_efficienza.py` (`CRITERIO`) prima dei confronti; strumenti in
`scripts/f1_efficienza.py`, test in `tests/test_f1_efficienza.py`.

Modifiche al codice, circoscritte:
- `modeling.py`: `set_projector_precision` e `ProjectorLinearBF16` (solo inferenza, nulla si salva); `fc1_input()`
  converte al dtype dei bias delle matrici invece che a quello dei pesi, uguale nel percorso storico (entrambi
  float32);
- `train_utils.py`: `supervised_chunked_ce` accanto a `chunked_ce`, che resta il percorso del modello e dei run.

Il trainer non cambia: l'adozione della loss nuova nei training è una decisione successiva.

### 25.1 Precisione delle matrici dei proiettori in inferenza

- **Checkpoint:** C3 al passo 3.605 del 32194 (`8b5e5c19…`), in sola lettura, controllato all'inizio e alla fine di ogni
  job GPU. Config della condizione BF16 del §24 (`vision_precision` "bf16", sha `203f1602…`), uguale nelle due
  condizioni.

| Condizione | Encoder | fc1 e fc2 di principale e rami 8, 16 | Norm, GELU, RMS e somma della reiniezione |
| --- | --- | --- | --- |
| PF32 (riferimento, = BF16 del 32238) | bf16 | float32 | float32 |
| PBF16 | bf16 | matrici bf16, bias float32, accumulo e uscita float32 | float32 |

- **Gestione in PBF16** (`F.GESTIONE_PBF16`):
  - matrici arrotondate una volta a bf16 da `set_projector_precision("bf16")` dopo il caricamento dell'adapter, fuori
    dai tratti cronometrati; le float32 non restano in memoria;
  - ingresso float32 dopo la norm del proiettore, convertito in bf16 dentro `ProjectorLinearBF16`;
  - `torch.mm(bf16, bf16, out_dtype=float32)`: accumulo float32 di cuBLAS, uscita non arrotondata; bias sommato in
    float32;
  - GELU sull'uscita float32 di fc1; l'uscita del principale si arrotonda a bf16 nell'hook degli embedding come nel
    riferimento.
  - `save_adapter`, `set_trainable` e il caricamento dell'adapter rifiutano i proiettori convertiti.
  - Su CPU `mm` con `out_dtype` non esiste: gli stessi fattori bf16 si moltiplicano in float32, solo per i test.
- **Collaudo GPU:** le due condizioni caricate insieme, sui 40 ingressi della latenza.
  - dtype dei pesi: encoder e decoder bf16, `sdpa`; nei proiettori solo `fc1.weight` e `fc2.weight` di PBF16 in bf16;
  - matrici PBF16 uguali alle PF32 arrotondate, ogni altro tensore uguale bit per bit;
  - registro degli operatori aten di un passaggio di ciascun proiettore (`TorchDispatchMode`):
    - PF32: due moltiplicazioni float32 e nessuna uscita bf16;
    - PBF16: esattamente due `mm` bf16 × bf16 → float32 e, fuori dalle viste, due sole conversioni float32 → bf16,
      quelle delle attivazioni con le forme attese; nessuna conversione delle matrici nel forward;
    - in entrambe norm e GELU in float32;
  - uscite di fc1 e fc2 contro il float64 sugli stessi fattori più il bias, entro 10⁻⁴ (scarto relativo L2);
  - GELU uguale bit per bit a `F.gelu` dell'uscita di fc1;
  - confine, norm, ingresso di fc1 (10⁻⁴ dal float64), residui e somma della reiniezione come nel §24.3.
  - **Riproduzione:** PF32 sulle prime 8 righe dei sette pacchetti contro le uscite BF16 archiviate del 32238.
    Disaccordi ammessi solo come quasi-pareggi ≤ 0,125.
  - **Prova PBF16** sulle stesse 56 righe.
  - **Descrittivi:** scarto PBF16/PF32 di proiettori e logit, accordo sul primo token, stato delle riduzioni bf16 di
    cuBLAS.
- **Inferenza:** sette pacchetti a batch 1, ordine delle condizioni alternato per pacchetto. PF32 contro le 5.166 uscite
  del 32238 ID per ID. Se coincidono, il riferimento è il punteggio BF16 del 32240: primario 60,33, coordinate
  124/150, PlotQA 0/64, UniMER 0/60.
- **Qualità:** come nel §24.4 con PF32 e PBF16 (primario, famiglie, componenti, IC95 appaiati del §22.6, coordinate
  solo PF32 o solo PBF16, PlotQA e UniMER con le uscite al limite, esempi che cambiano esito per compito).
- **Costi** (`F.LATENZA_P`, `F.MEMORIA_P`; stessa H100):
  - TTFT e prefill col metodo del 32223 (3 riscaldamenti, 5 giri alternati, 5 ripetizioni), token cronometrato contro
    `generate()`;
  - TPOT: `generate()` con 1 e con 32 token nuovi (EOS soppresso), (t32 − t1)/31, 3 giri × 2 ripetizioni;
  - soli proiettori: feature catturate una volta, principale più rami con eventi CUDA (10 riscaldamenti, 30 iterazioni,
    3 giri), per capire quanta parte del guadagno arriva alla TTFT;
  - memoria in un processo per condizione; per PBF16 dopo la preparazione delle matrici.
- **Lettura** (§24.6 con PF32 come riferimento fisso): PBF16 ammessa con primario ≥ PF32 − 3 punti e ogni famiglia
  ≥ PF32 − 5; più veloce se il guadagno di TTFT supera la variabilità maggiore dei giri. PBF16 se ammessa e più veloce,
  altrimenti PF32, anche quando il guadagno è indistinguibile dal rumore. La scelta fissa la configurazione del §25.3.

### 25.2 Loss sulle sole posizioni supervisionate (training F1)

- **Prima:** `chunked_ce` applica la testa di Violetto a tutte le posizioni di `hidden[:, :-1]`. Nel run C3 hanno label
  223.376 posizioni su 24.059.604.
- **Ora** (`supervised_chunked_ce`):
  - seleziona gli stati con `labels[:, 1:] != -100` (maschera booleana, ordine riga per riga);
  - poi `_softcapped_logits` e la cross-entropy a blocchi di 2.048 posizioni selezionate, ciascuno con checkpoint;
  - il decoder elabora sempre l'intera sequenza;
  - soft-capping, somma float32 e media sui token validi come prima;
  - senza label valide la loss è 0, collegata al grafo, e i gradienti sono nulli.
  - Nelle posizioni non selezionate il gradiente degli stati è zero, come in `chunked_ce`, dove quelle righe hanno
    gradiente dei logit nullo. La sola differenza attesa è l'ordine delle somme float32.
- **Test CPU:** padding, risposte di lunghezza diversa, una riga senza supervisione, label sull'ultima posizione, blocchi
  da 1, 2, 3 e 2.048. Loss entro 10⁻⁶ relativo (accumulo float32), gradienti uguali entro 10⁻¹⁴ in float64. Lotto
  senza label: 0 e gradienti nulli. Testa vera di un Limite piccolo.
- **Collaudo GPU** (`F.TOLLERANZE_LOSS`, `F.TEMPI_LOSS`):
  - stato del passo 3.500 del run C3 (adapter, ottimizzatore NorMuon e AdamW, schedule), sha256 registrati dalla
    verifica e ricontrollati alla fine;
  - minibatch reali 3.500-3.507 ricostruiti come nel trainer e uguali a `consumati.tsv` e `passi.jsonl`;
  - precisione storica: encoder FP32, Violetto bf16, `train()` con l'encoder in `eval()`; seme fissato prima di ogni
    forward.
  - **Controlli:**
    - forward del trainer (`model(**batch).loss`) uguale alla scomposizione usata;
    - riproduzione del passo 3.500 del run: loss entro 10⁻³ e norma del gradiente entro 10⁻² relativi;
    - equivalenza su 3.500-3.503 con tre ripetizioni alternate per percorso. Per loss, gradiente di ogni tensore
      addestrabile e aggiornamento: distanza fra i percorsi ≤ max(2 × distanza fra ripetizioni dello stesso percorso,
      minimo), con minimi 10⁻⁵ (loss), 10⁻³ (gradienti) e 10⁻² (aggiornamento), relativi;
    - aggiornamento dell'adapter con il vero NorMuon più AdamW (clip del gradiente compreso), dallo stesso stato, per
      ciascun insieme di gradienti; learning rate invariati;
    - lotto senza supervisione: loss 0 e gradienti presenti e nulli nei due percorsi.
  - **Tempi:** passo completo (zero_grad, forward, loss, backward, clip, passo dell'ottimizzatore) sincronizzato,
    dopo 2 passi di riscaldamento; 5 giri sugli 8 minibatch, percorsi alternati, stato ripristinato fuori dal tempo.
    Mediana dei giri e variabilità; picco di memoria allocata per passo. Scomposizione delle fasi descrittiva.
- **Lettura:** equivalente se tutti i controlli sono veri; più veloce se il risparmio mediano supera la variabilità
  maggiore. Raccomandazione `supervisionate` per i training successivi se equivalente e più veloce o con meno memoria.
  Il risparmio sull'intero run è una stima (passi × risparmio per passo), non una misura.

### 25.3 Throughput delle valutazioni a batch 1, 2, 4 e 8

- **Campione** (`F.campione_batch`, costruito e scritto dalla verifica CPU prima dei job GPU): 448 esempi di sviluppo.
  - Quote: 64 pilota, 32 lettere, 96 `mm-sviluppo`, 64 stile nuovo, 64 supplemento, 96 sviluppo v4, 32 elenco.
  - In ogni pacchetto: terzili delle patch native dell'immagine e classe della risposta archiviata a batch 1 nel
    32238: breve 1-3 token, media 4-11, lunga ≥ 12 o senza EOS.
  - Celle mescolate col seme 20261206 per pacchetto, un esempio per cella a turno.
- **Configurazione:** quella scelta dalla lettura del §25.1; raggruppamento per lunghezza del prompt di
  `generation.generate_all`.
- **Misure:**
  - riscaldamento di 16 esempi per batch, poi 3 passaggi completi con l'ordine dei batch ruotato;
  - esempi al secondo (mediana dei passaggi) e picco di memoria allocata e riservata;
  - uscite per ID contro batch 1 nello stesso job: testo, EOS e token generati;
  - divergenze per pacchetto, con il primo token diverso e la distanza dei primi due logit a batch 1;
  - effetto sul punteggio: uscite del campione sostituite in quelle complete della configurazione scelta;
  - batch 1 del job confrontato con l'inferenza del §25.1.
- **Lettura:** un batch è equivalente sul campione se tutte le uscite coincidono con batch 1. Il riferimento scientifico
  resta batch 1 finché l'equivalenza è verificata solo sul campione.

### 25.4 Catena di job

1. Verifica CPU (`slurm/f1_efficienza_verifica_cpu.sbatch`): test, checkpoint, config, archivio del 32238 e punteggio
   32240 riprodotto, campione della latenza, campione del batching, stato del passo 3.500 e minibatch, letture su
   scenari noti.
2. Collaudo GPU dei proiettori (`afterok` sulla verifica).
3. Inferenza GPU (`afterok` sul collaudo).
4. Costi GPU: memoria PF32 e PBF16 in due processi, latenza (`afterok` sul collaudo, `afterany` sull'inferenza).
5. Loss GPU (`afterok` sulla verifica, `afterany` sui costi).
6. Punteggio CPU dei proiettori (`afterok` su inferenza e costi).
7. Batching GPU (`afterok` sul punteggio, `afterany` sulla loss).
8. Sintesi CPU (`afterok` su punteggio e batching, `afterany` sulla loss).

Tutti con `--kill-on-invalid-dep=yes`; uscite in directory nuove sotto `outputs/f1-efficienza/`. Durante la catena il
clone sul cluster non si aggiorna.

Catena inviata sul commit `1039e8d`: verifica 32241, collaudo 32242, inferenza 32243, costi 32244, loss 32245,
punteggio 32246, batching 32247, sintesi 32248.

### 25.5 Collaudo della loss 32245 non conforme: diagnosi registrata

- **Esito del 32245** (`outputs/f1-efficienza/loss-32245/loss.json`, sha256 `83df1bf4…`): non conforme per un solo
  controllo, `gradienti_entro_tolleranza`. Gli altri 12 controlli sono veri.
  - Al passo 3.501 i sei gradienti del principale (norm, fc1, fc2) distano fra i percorsi da 2,38 a 2,60 volte la
    distanza massima fra ripetizioni dello stesso percorso, oltre il fattore 2 registrato. Nei passi 3.500, 3.502 e
    3.503 il rapporto resta fra 1,11 e 1,96; nei rami fra 1,16 e 1,69 e nelle righe dei token visivi fra 1,12 e 1,44
    in tutti i passi.
  - La loss coincide bit per bit ai passi 3.501 e 3.502 e differisce di 1,1·10⁻⁷ e 1,4·10⁻⁷ relativi negli altri due.
    Coseni dei gradienti fra i percorsi da 0,99961 (righe dei token visivi) a 0,99998. Aggiornamento dell'adapter entro la tolleranza, lotto
    senza supervisione con loss 0 e gradienti nulli, passo 3.500 del run riprodotto.
  - Il rumore fra ripetizioni dello stesso percorso è già da 0,4 a 2,4% relativo: il backward del decoder bf16 non è
    deterministico.
  - L'esito del 32245 resta non conforme per la regola registrata.
- **Ipotesi.** La testa di Violetto è in modo `oracle_exact`: logit da `F.linear` in bf16 arrotondati prima della
  conversione in float32, e nel backward il gradiente degli stati è un prodotto bf16 sulle 151.680 righe del
  vocabolario. Il kernel dipende dal numero di righe: da 6.608 a 6.976 in `chunked_ce`, da 58 a 75 nel percorso nuovo.
  Gli arrotondamenti bf16 del gradiente che torna al decoder cambiano quindi con la selezione. L'attesa del §25.2 («la
  sola differenza attesa è l'ordine delle somme float32») non teneva conto di questo arrotondamento.
- **Diagnosi** (`F.DIAGNOSI_LOSS`, `F.LETTURA_DIAGNOSI_LOSS`, `scripts/f1_efficienza.py diagnosi-loss`, launcher
  `slurm/f1_efficienza_diagnosi_loss.sbatch`), registrata dopo il 32245 e prima del job. Stesso stato del passo 3.500,
  minibatch 3.500-3.503, precisione storica e seme del 32245.
  - Gradiente della loss rispetto agli stati finali del decoder nei due percorsi, 3 ripetizioni alternate, con la testa
    del modello (stati bf16) e con una testa in float32: stessa formula di `_softcapped_logits`, logit da `F.linear` su
    stati e matrice in float32 con TF32 spento. Prima si verifica che la replica bf16 della formula coincida bit per bit
    con la testa del modello.
  - Per entrambe: zeri nelle posizioni non supervisionate, ripetibilità bit per bit in ciascun percorso, distanza
    relativa ed elementi diversi sulle posizioni supervisionate; con la testa bf16 anche le distanze in ulp.
  - Gradienti di tutti i tensori addestrabili con la testa in float32 nei due percorsi, con le distanze e le tolleranze
    del §25.2.
- **Lettura registrata.** Ipotesi confermata se:
  - (a) nelle posizioni non supervisionate il gradiente degli stati è zero in entrambi i percorsi;
  - (b) con la testa in float32 il gradiente degli stati differisce fra i percorsi al più di 10⁻⁴ relativo;
  - (c) con la testa in float32 loss e gradienti di tutti i tensori addestrabili sono entro le tolleranze del §25.2 a
    ogni passo.

  Se confermata, la differenza del 32245 viene dagli arrotondamenti bf16 della testa, che dipendono dal numero di
  righe, e i due percorsi calcolano la stessa funzione. Altrimenti la differenza non è spiegata dalla testa e il
  percorso nuovo non si raccomanda.
- La diagnosi parte dopo la catena, col clone del cluster aggiornato al commit che la contiene.

### 25.6 Esito (job 32241-32249)

Catena sul commit `1039e8d`, diagnosi sul commit `418949a`. Tutti i job GPU sulla stessa H100 NVL (lagrange0,
`55e37d33…`), checkpoint in sola lettura, riservato chiuso. Rapporto: `rapporti/f1-efficienza-32241-32249/` sul Mac.

- **Job:**
  - conformi: verifica 32241 (773 controlli dei test, 23/23), collaudo 32242 (19/19), inferenza 32243 (24/24), costi
    32244 (memoria 9/9 per condizione, latenza 15/15), batching 32247 (10/10), diagnosi 32249 (10/10);
  - validi: punteggio 32246 (26/26) e sintesi 32248 (15/15);
  - **non conforme:** collaudo della loss 32245 (12/13).
- **1. Proiettori.** PF32 rigenera le 5.166 uscite del 32238; PBF16 coincide con PF32 in 5.121 righe.
  - Primario 60,33 → 60,21, −0,13 [−0,48; +0,23]; nessuna famiglia con IC95 lontano dallo zero; coordinate 124 → 125
    su 150; PlotQA 0/64 e UniMER 0/60 in entrambe.
  - TTFT 44,44 → 44,07 ms (−0,37), sotto la variabilità di PBF16 (0,93 ms, dal primo giro). Soli proiettori 1,12 →
    0,60 ms; TPOT 30,43 → 30,41 ms.
  - Picco allocato 3,316 → 3,259 GiB.
  - Per la lettura registrata **resta PF32**: PBF16 è ammessa, ma il guadagno al primo token non supera la variabilità.
- **2. Loss sulle posizioni supervisionate.**
  - Passo completo 916,9 → 847,8 ms (−69,2 ms, −7,5%, oltre la variabilità di 25,7 ms); picco allocato 39,09 →
    23,44 GiB.
  - Loss uguale; aggiornamento dell'adapter entro la tolleranza.
  - Gradienti oltre il fattore 2 registrato al passo 3.501: 32245 non conforme.
  - Diagnosi (§25.5): con la testa del modello il gradiente degli stati è nullo fuori dalle posizioni supervisionate e
    differisce sul 25-27% degli elementi supervisionati, per lo più di 1 ulp bf16. Con la testa in float32 la loss
    coincide bit per bit, ma il gradiente degli stati differisce ancora di 3,6-5,5·10⁻⁴ (soglia 10⁻⁴). I gradienti
    degli addestrabili restano a distanze uguali a quelle con la testa bf16 e fuori tolleranza ai passi 3.500 e 3.501.
  - **Ipotesi non confermata**: per la lettura registrata il percorso nuovo non si raccomanda e il trainer resta su
    `chunked_ce`.
  - Proposta: un confronto col riferimento float64 della testa, per stabilire se il percorso nuovo è preciso quanto il
    vecchio. Decide Davide.
- **3. Batching.**
  - Throughput sul campione di 448 esempi: 4,78, 7,39, 11,78 e 19,13 esempi/s a batch 1, 2, 4 e 8 (×1,55, ×2,47,
    ×4,00). Picco allocato 3,316, 3,435, 3,659 e 4,107 GiB.
  - Uscite uguali a batch 1: 442, 437 e 440 su 448. Divergenze anche oltre i quasi-pareggi: 1, 4 e 3, fino a 0,54 di
    distanza dei logit.
  - Esiti cambiati sul campione: 0, 2 e 0 (primario +0,00, +0,07, +0,00).
  - **Batch 1 resta il riferimento scientifico.**
- **Stime, non misure:** circa 4,2 minuti in meno per run da 3.605 passi con la loss nuova; circa 2,9 minuti invece di
  11,4 per una valutazione completa dello sviluppo a batch 8.

## 26. Precisione mista e batch per i training di C3 (incarico di Davide del 2026-12-06)

Davide ha scelto la precisione mista per i training successivi. Questo collaudo breve su H100 ne misura il guadagno e
indica il batch da portare alla ricerca degli iperparametri. Training completo, ricerca dei learning rate, loss nuova e
qualità finale restano per la fase successiva; il riservato resta chiuso e i checkpoint in sola lettura. Condizioni,
gruppi, misure, tolleranze e letture sono registrati qui e in `src/limite_vl/f1_precisione_mista.py` (`CRITERIO`) prima
del job; strumenti in `scripts/f1_precisione_mista.py`, test in `tests/test_f1_precisione_mista.py`.

Modifica al codice, circoscritta: in `modeling.py` fc1 e fc2 dei proiettori diventano `ProjectorLinear`, un `nn.Linear`
con gli stessi tensori, la stessa inizializzazione e, per default, lo stesso forward (uguale bit per bit, anche nei
gradienti; checkpoint e adapter invariati). `set_projector_matmul("bf16")` attiva i prodotti bf16 con pesi master
float32 (`MatmulBF16Float32`); è reversibile e non si salva. Il trainer non cambia: l'adozione nei training è il passo
successivo.

- **Stato:** config registrata di C3 (`config/runs/f1-architetture-3-C.json`, `chunked_ce`), stato del passo 3.500 del
  run 32194 (adapter, NorMuon e AdamW, schedule; sha256 della verifica 32241), lo stesso del collaudo 32245.
- **Un'unica allocazione GPU:** un modello, un adapter e un ottimizzatore; le due torri di SigLIP2 (FP32 e BF16 = FP32
  arrotondata) restano caricate durante il punto 1 e si scambiano fuori dai tempi. Stato (pesi, ottimizzatori,
  schedule) ripristinato prima di ogni passo, seme fissato prima di ogni forward.

### 26.1 Precisione a batch 16

| Condizione | SigLIP2 | fc1 e fc2 di principale e rami 8, 16 | Violetto | Pesi, stati, norm, GELU, RMS e somma della reiniezione |
| --- | --- | --- | --- | --- |
| RIF (riferimento 32194) | FP32 | float32 | bf16 | float32 |
| MISTA (scelta di Davide) | bf16, congelato | prodotti bf16, accumulo e uscita float32, pesi float32 | bf16 | float32 |

- **Gestione di MISTA** (`M.GESTIONE_MISTA`):
  - feature dell'encoder in float32 al confine coi proiettori (§24);
  - in fc1 e fc2 ingresso e matrice float32 convertiti in bf16 a ogni forward, `torch.mm(bf16, bf16,
    out_dtype=float32)`, bias float32 sommato in float32;
  - nel backward il gradiente in arrivo si arrotonda a bf16; gradiente dell'ingresso e della matrice con fattori bf16,
    accumulo e uscita float32;
  - LayerNorm per patch del principale, LayerNorm affine dopo lo shuffle dei rami 8 e 16 e GELU in float32;
  - RMS e somma della reiniezione in float32, un arrotondamento al dtype del decoder;
  - gradienti e stati di NorMuon e AdamW float32; Polar Express di NorMuon in bf16 come nel riferimento.
- **Minibatch:** i reali 3.500-3.507 del collaudo 32245, ricostruiti come nel trainer e uguali a `consumati.tsv` e
  `passi.jsonl` (token totali, con label e immagine).
- **Esame del percorso eseguito**, un passo completo per condizione sul minibatch 3.500 con il registro degli operatori
  aten per regione (encoder, proiettori, reiniezione, decoder, loss, backward, ottimizzatori):
  - encoder: moltiplicazioni e attenzione in float32 (RIF) o bf16 (MISTA), TF32 spento, uscita nel dtype della torre,
    ingresso dei proiettori uguale all'uscita convertita in float32;
  - proiettori, ogni chiamata: RIF due moltiplicazioni float32 e nessuna uscita bf16; MISTA esattamente due `mm` bf16 ×
    bf16 → float32 e, fuori dalle viste, quattro sole conversioni float32 → bf16 (due attivazioni e due matrici, con le
    forme attese); norm e GELU float32 in entrambe;
  - reiniezione: due somme (blocchi 0 e 1), RMS e somma con soli ingressi e uscite float32, un solo arrotondamento;
  - decoder, loss e ottimizzatori: stesso multinsieme di operatori e dtype nelle due condizioni;
  - backward: le sole differenze sono 12 moltiplicazioni per chiamata dei proiettori (4 per proiettore), bf16 × bf16 →
    float32 in MISTA, float32 in RIF;
  - pesi: encoder tutto float32 o tutto bf16, decoder ≥ 99% bf16, adapter, gradienti e stati degli ottimizzatori
    float32, gradienti finiti, `sdpa` nell'encoder e nel decoder;
  - uscite di fc1 e fc2, gradiente dell'ingresso e della matrice contro il float64 sugli stessi fattori (bf16 in
    MISTA), entro 10⁻⁴ (scarto relativo L2).
- **Confronto numerico** per minibatch dallo stesso stato, 3 ripetizioni alternate per condizione: loss, finitezza dei
  gradienti, norma prima del clip, gradienti e aggiornamento (dopo clip e ottimizzatori) di principale, rami 8 e 16 e
  delimitatori. Distanze relative fra condizioni col rumore fra ripetizioni della stessa condizione e coseno. RIF
  riproduce il passo 3.500 del run (loss entro 10⁻³, norma entro 10⁻² relativi).
- **Tempi** (`M.TEMPI`): passi completi (zero_grad, forward, `chunked_ce`, backward, clip, ottimizzatori, schedule)
  sincronizzati, minibatch già sulla GPU, quindi senza il caricamento dei dati. 2 passi di riscaldamento per condizione,
  poi 5 giri sugli 8 minibatch con l'ordine delle condizioni ruotato per giro e minibatch. Mediana dei giri, variabilità
  (massimo − minimo dei giri), esempi al secondo. Picco di memoria allocata per passo, anche netto della torre inattiva.
- **Lettura** (`M.LETTURA_PRECISIONE`): guadagno = RIF − MISTA per passo, distinguibile se supera la variabilità
  maggiore; accelerazione e memoria. Il confronto numerico è descrittivo (la scelta è già di Davide); il collaudo è
  conforme se i controlli tecnici sono veri, gradienti finiti compresi.

### 26.2 Batch con la precisione mista

- **Gruppi di 32 esempi reali:** le coppie di minibatch consecutivi (2k, 2k + 1) del run, i lotti che vedrebbe un
  training a batch 32 nello stesso ordine.
  - standard: (3.500, 3.501), (3.502, 3.503), (3.504, 3.505), (3.506, 3.507);
  - lunghi (`gruppi_lunghi`): le 4 coppie con la lunghezza riempita massima più alta in `passi.jsonl` del 32194, a
    parità la somma, poi k: (2.910, 2.911), (2.668, 2.669), (1.772, 1.773), (762, 763); il minibatch più lungo di ciascuna ha
    469 o 470 posizioni per riga (il massimo del run è 470), contro 413-437 dei gruppi standard.
- **Configurazioni:**
  - B16: due passi ordinari da 16 (i minibatch originali), riferimento di velocità;
  - B32F: un passo sui 32 esempi nell'ordine originale, padding unico;
  - B32A: due microbatch dentro il gruppo, i 16 più corti e i 16 più lunghi per lunghezza della sequenza multimodale
    (ordinamento stabile), padding separato. Loss di ciascun microbatch pesata con i suoi token supervisionati sul totale
    dei 32, gradiente accumulato; clip, ottimizzatori e schedule una volta. La loss pesata è la stessa di B32F.
- **Misure** (`M.TEMPI_BATCH`), torre FP32 liberata prima:
  - riscaldamento e prova della memoria per gruppo (B32F, B32A, B16); un esaurimento di memoria di B32F si registra col
    gruppo e la prova continua con B32A;
  - B32F contro B32A dallo stesso stato, 3 ripetizioni alternate: loss, gradienti e aggiornamento come nel §26.1;
  - 5 giri a configurazioni ruotate; esempi al secondo = 32 × gruppi / somma dei tempi del giro, mediana e variabilità;
    tempo per passo (B16) o per aggiornamento (B32F, B32A); per tutti i gruppi e separatamente standard e lunghi;
  - posizioni di padding, token processati, picco di memoria allocata e riservata;
  - a parte, descrittivi: preparazione dei dati (esempi dai PNG, collate, copia sulla GPU) e scomposizione delle fasi.
- **Lettura** (`M.LETTURA_BATCH`): una configurazione a batch effettivo 32 è eseguibile se completa gli 8 gruppi senza
  esaurire la memoria con un picco allocato entro il 90% della memoria della GPU. Si propone per il confronto dei
  learning rate quella eseguibile con più esempi al secondo se il guadagno su B16 è distinguibile (oltre la variabilità
  maggiore) e almeno del 10%; altrimenti batch 16. B32F contro B32A e padding si riportano senza cambiare la proposta.
  Decide Davide.

### 26.3 Catena di job

1. Verifica CPU (`slurm/f1_precisione_mista_verifica_cpu.sbatch`): verifiche mirate (prodotti bf16 dei proiettori,
   esami dei dtype degli operatori, microbatch e accumulo 2×16, letture) e test dei moduli riusati (lista del 32241),
   config, stato del passo 3.500, minibatch del run, 3.500-3.507 uguali alla verifica 32241, gruppi lunghi ricalcolati
   e scritti in `gruppi.json`, letture su scenari noti.
2. Collaudo GPU (`slurm/f1_precisione_mista_collaudo.sbatch`, `afterok` sulla verifica, `--kill-on-invalid-dep=yes`).

Uscite in directory nuove sotto `outputs/f1-precisione-mista/`; durante la catena il clone sul cluster non si aggiorna.

- **Prima catena** sul commit `454ff3e` (verifica 32261, collaudo 32262): annullata dopo 4 min 45 s di verifica, su
  indicazione di Davide. Nel 32241 il launcher aveva avviato tutti e tre i collaudi simulati storici (architetture,
  RMS, serie 3); per i richiami annidati quello di base era stato eseguito tre volte e quello RMS due.
- **Verifiche mirate:** con `LIMITE_SALTA_COLLAUDI_SIMULATI=1` i quattro collaudi simulati da capo a fondo
  (architetture, RMS, serie 3 e quello del §26) non si eseguono; gli altri test dei file sì, e il log segnala il salto.
  Senza la variabile i test restano quelli di prima. Il collaudo simulato del §26 (`cmd_collaudo` su CPU con un C3
  piccolo e un esaurimento di memoria simulato di B32F) è stato eseguito sul Mac: 118 controlli superati.
- **Seconda catena** sul commit `e0b4eaa`: verifica 32263, collaudo 32264.

### 26.4 Esito (job 32263-32264)

Verifica 32263 conforme: 11/11 controlli e 754 controlli dei test, 4 collaudi simulati saltati, 19 min 10 s. Collaudo
32264 conforme: 24/24 controlli, 5 min 36 s, una H100 NVL (`23fa2f27…`, la stessa dei run 32162-32224) in un'unica
allocazione. Stato del passo 3.500 invariato; passo 3.500 del run riprodotto. Rapporto:
`rapporti/f1-precisione-mista-32263-32264/` sul Mac.

- **dtype nel percorso eseguito:**
  - encoder: 151 `addmm` e 25 attenzioni in float32 (RIF) o bf16 (MISTA), TF32 spento, confine float32 esatto;
  - proiettori in MISTA: due `mm` bf16 × bf16 → float32 e quattro conversioni a bf16 per chiamata; norm e GELU float32;
  - prodotti contro float64 entro 5,1·10⁻⁶;
  - reiniezione RMS in float32 con un arrotondamento;
  - decoder, loss e ottimizzatori uguali fra le condizioni; nel backward differiscono solo le 12 moltiplicazioni dei
    proiettori;
  - pesi, gradienti e stati float32.
- **1. Precisione a batch 16** (minibatch 3.500-3.507):
  - RIF 902,6 ms per passo, MISTA 341,0 ms: −62,2%, ×2,65, da 17,73 a 46,92 esempi/s, oltre la variabilità (57,4 ms,
    tutta dal primo giro di MISTA);
  - picco allocato netto da 39,24 a 38,41 GiB.
  - Loss e gradienti finiti; loss diversa da 0,25 a 3,3% relativo. Gradienti dei proiettori diversi del 10-37%
    (rumore fra ripetizioni ≤ 1,1%, coseno 0,981-0,995); aggiornamenti diversi del 7-17% (rumore 2-5%, coseno
    ≥ 0,985).
  - Il collaudo non separa l'encoder BF16 dai prodotti bf16 dei proiettori.
- **2. Batch con la precisione mista** (8 gruppi da 32, esempi/s, mediana dei 5 giri):
  - B16 44,60, B32F 47,09 (+5,6%, nel rumore), B32A 50,67 (+13,6%, variabilità 0,27);
  - padding 34.957, 39.501 e 21.901 posizioni; picco allocato 41,77, 78,77 e 41,97 GiB; nessun esaurimento di
    memoria;
  - B32F contro B32A: aggiornamenti a 0,96-1,03 volte il rumore fra ripetizioni, coseno ≥ 0,9987.
- **Lettura registrata:** **batch effettivo 32 (B32A)**, eseguibile su tutti i gruppi entro il margine di memoria,
  +13,6% di esempi al secondo su B16, oltre la variabilità. Decide Davide.
- Tempi senza caricamento dei dati: preparazione a parte 0,086 s per 32 esempi; nel run 32194 la preparazione sincrona
  del trainer ha mediana 0,047 s per 16 esempi, circa il 14% di un passo MISTA.

### 26.5 Integrazione nel trainer operativo (incarico di Davide del 2026-12-09)

La precisione mista del §26.1 si sceglie dalla ricetta e passa per l'ingresso ordinario (`slurm/train.sbatch` →
ricetta → `addestra`), con checkpoint, ripresa e valutazioni. Batch 16, un microbatch, `chunked_ce` e ottimizzatori
invariati; batch, learning rate, warmup e mix del training principale restano aperti.
- **Ricetta:** `modello.vision_precision: "bf16"` e `modello.prodotti_proiettori: "bf16"`. Nella config del trainer
  entra `prodotti_proiettori` solo se "bf16"; la ricetta del 32194 risolve la config di prima e le destinazioni già
  registrate si riprendono. `valida_config` vuole l'encoder BF16 e `generazione_batch` 1.
- **Training:** `modello_reale` carica la torre BF16 (`from_pretrained`) e applica `set_projector_matmul("bf16")` dopo la
  costruzione, quindi anche dopo ogni riavvio. `addestra` controlla il modo prima del primo passo, dopo ogni valutazione
  e in ogni passo dai forward di fc1 e fc2 (sonda scritta in `passi.jsonl`). Niente autocast, adapter float32.
- **Valutazioni:** convenzione delle valutazioni scientifiche, encoder BF16, prodotti fp32, batch 1
  (`prodotti_in_valutazione` in `predici`); all'uscita torna il modo del training, prima del backward successivo.
  `valutazioni.jsonl` registra i forward fp32 e il dtype della torre. Le valutazioni dei run storici non cambiano.
- **Pesi iniziali:** `verifica_inizializzazione` ammette i pesi C3 registrati con l'encoder FP32 solo nel run misto e
  registra la differenza; sha256, impronta, norm, larghezze, blocco, rami, reiniezione e ordine restano controllati.
- **Manifest ed esito:** precisione richiesta, effettiva (dtype della torre, modo di ogni fc1 e fc2, dtype dell'adapter)
  e attesa; modo del training e delle valutazioni e passi sondati.
- **Collaudo H100** (`config/runs/c3-mm1-mista-collaudo.json`): la ricetta del 32194 con i due campi in bf16, coda
  STORICA, valutazione dopo il primo passo (`lettere-sviluppo`, `elenco-sviluppo`) e alla fine. La destinazione riparte
  dallo stato del passo 3.500 del 32194, copiato in sola lettura (`slurm/f1_precisione_mista_integrazione_cpu.sbatch
  prepara`), e `slurm/train.sbatch` prosegue fino al passo 3.605. Il passo 3.500 si confronta con la MISTA del 32264
  sullo stesso stato, minibatch e coda (`... confronto`): loss entro 1e-3, norma prima del clip entro 1e-2, norme per
  gruppo dei gradienti entro 1e-2 (o il rumore del 32264, se maggiore) e degli aggiornamenti entro il rumore fra
  ripetizioni del 32264; più precisione effettiva, sonda, dtype nei checkpoint e aggiornamento riletto dai checkpoint
  3.500 e 3.501. Solo il passo 3.500 ha lo stato del 32264: il 32264 misura ogni minibatch dallo stato del passo 3.500,
  il trainer prosegue in sequenza.
- **Ripresa su H100** (`config/runs/c3-mm1-mista-ripresa.json`): la stessa ricetta con un'altra destinazione, preparata
  allo stesso modo. `slurm/f1_precisione_mista_interrompi_cpu.sbatch`, lanciato con una dipendenza «after» dal job GPU,
  sorveglia il log dal cluster, interrompe il job con `scancel` durante la valutazione del passo 3.501 (dopo
  `lettere-sviluppo`, prima della fine di `elenco-sviluppo`), rilancia lo stesso `train.sbatch` e, dopo la sua riuscita,
  il confronto con l'opzione `--continuo`: due tentativi (dal 3.500, interrotto, e dal 3.501), `lettere-sviluppo` già
  presente alla ripresa ed `elenco-sviluppo` rifatta, primo passo dopo la ripresa coi prodotti bf16; contro il run
  continuo coppie, valutazioni e loss del passo 3.500 entro 1e-3, scarti dei passi successivi, dell'adapter finale e
  delle predizioni registrati senza criterio (backward non deterministico sulla GPU).
- **Esiti.**
  - *Verifiche CPU:* ricetta 32401 e 32415 conformi (pesi iniziali C3 fp32 ammessi nel run misto, differenza
    registrata); preparazioni 32402 e 32416 conformi (15/15); test 32400 (i 16 file del 32395, 1084 controlli, stessi
    messaggi) e 32424 (`test_ricetta`, ripresa simulata dopo il primo pacchetto) conformi; 32399 e 32413 su commit
    precedenti (32413: interruzione simulata prima del primo pacchetto, corretta in a1ce7c6).
  - *Run continuo 32403* (H100, dal passo 3.500 al 3.605 in 4 min 24 s, valutazioni ai passi 3.501 e 3.605): conforme.
    La sorveglianza dal Mac non ha raggiunto la valutazione del passo 3.501 (VPN spenta), da cui la sorveglianza sul
    cluster.
  - *Confronto 32412* (15/15) del 32403 col 32264: al passo 3.500 loss 0.03411657363, uguale alla MISTA (scarto 0; dal
    RIF 2.2%); norma prima del clip 0.319843 (scarto 2.1e-4 dalla media, ampiezza fra le ripetizioni MISTA 2.1e-4);
    gradienti per gruppo con scarti 3.5e-5–3.3e-4 (soglie ≥ 1e-2), aggiornamenti 1.9e-5–6.4e-4 (delimitatori; soglie
    0.0275–0.0398). Aggiornamento riletto dai checkpoint 3.500 e 3.501 uguale a `passi.jsonl` entro 4e-8; torre bf16,
    prodotti bf16 in tutti i 105 passi, valutazioni coi prodotti fp32 e batch 1, adapter e stati float32.
  - *Ripresa:* job 32419 interrotto dalla sorveglianza 32420 alle 08:49:09, dopo `lettere-sviluppo` del passo 3.501
    (180 righe) e durante `elenco-sviluppo`. 32420 si è poi fermato su `sacct`, che dai nodi non raggiunge slurmdbd
    (sostituito da squeue/scontrol e dal log di slurmstepd in a1ce7c6, verifica 32425): ripresa 32421 inviata a mano,
    stesso `train.sbatch`, conforme (dal checkpoint del passo 3.501, `lettere-sviluppo` già presente, `elenco-sviluppo`
    rifatta in 47.6 s, poi fino al 3.605). Il confronto 32422 si è fermato all'avvio per il controllo degli argomenti
    del launcher, corretto in a1ce7c6.
  - *Confronto 32423* (23/23) della ripresa: contro il 32264 loss uguale (scarto 0), norma 0.319765 (scarto 3.2e-5),
    gradienti per gruppo 1e-6–1.6e-3 (delimitatori), aggiornamenti 1.7e-5–5.2e-4; due tentativi (3.500 senza fine,
    3.501), primo passo dopo la ripresa coi prodotti bf16. Contro il run continuo 32403: coppie (passo, ID) e valutazioni
    uguali, loss del passo 3.500 identica (norma 2.4e-4); nei 105 passi loss con scarto relativo mediano 6.2e-3
    (massimo 3.1e-2) e norma 1.0e-2 (massimo 0.19), adapter finale con scarto relativo ~1e-5 per gruppo, predizioni
    identiche (788 righe su 788 ai passi 3.501 e 3.605). Il backward sulla GPU non è deterministico: lo stesso passo
    3.500 ripetuto dà norme diverse di ~2e-4 (come fra le ripetizioni del 32264), che i passi successivi amplificano.
  - Passi successivi accanto al 32194 (fp32, senza criterio): loss media 0.20800 (32403) e 0.20776 (32421) contro
    0.20794; mediana dei secondi per passo 0.43 s, picco di memoria 43.3 GB (non è una stima di throughput).

### 26.6 Batch effettivo 32 nel trainer operativo (incarico di Davide del 2026-12-10)

Il B32A del §26.2 (32 esempi in due microbatch da 16 ordinati per lunghezza, padding separato, loss pesata sui token
supervisionati) si sceglie dalla ricetta e passa per l'ingresso ordinario, con registri, valutazioni e ripresa. Un solo
trainer e `slurm/train.sbatch`. Il batch 32 resta un candidato per F1; learning rate, warmup e mix restano aperti.
- **Ricetta:** `piano.esempi_per_passo` resta il batch effettivo (esempi per aggiornamento). Il campo facoltativo
  `addestramento.esempi_per_microbatch` (intero ≥ 1, minore di `esempi_per_passo` e suo divisore) attiva l'accumulo;
  per 32/16 basta aggiungere `"esempi_per_microbatch": 16` alla sezione `addestramento` di una ricetta con
  `"esempi_per_passo": 32`. Senza campo resta il percorso storico a un forward e un backward: config, identità delle
  destinazioni registrate e risultati invariati (bit per bit contro `42b93ab` sul trainer CPU ridotto, coi prodotti
  fp32 e bf16). Il campo entra nella config `limite-vl-f1/7` solo se dichiarato; manifest (`microbatch`) ed esito
  (passi per numero di microbatch, microbatch eseguiti) registrano la scelta. Una destinazione registrata senza campo
  non si riprende con la ricetta che lo dichiara, e viceversa.
- **Passo:** gli esempi del lotto del piano si preparano una volta; `train_utils.dividi_microbatch` li ordina per
  lunghezza della sequenza multimodale, con la posizione come spareggio (la divisione del 32264), e forma microbatch da
  16. Un ultimo lotto di al più 16 esempi è un solo microbatch nell'ordine del piano; nessun microbatch è vuoto. Ogni
  microbatch ha il proprio collate con la coda della ricetta. t_i conta le posizioni supervisionate dopo lo shift
  (`labels[:, 1:] ≠ IGNORE`, il denominatore di `chunked_ce`), T = Σ t_i e i pesi sono t_i / T (`pesi_accumulo`; con
  T = 0 pesi nulli, come la loss 0 di `chunked_ce`). Il backward di loss_i · t_i / T precede il forward successivo; la
  loss del passo è Σ w_i loss_i. Così lo scalare che arriva al decoder è 1 / T come nel lotto fisico, mentre la media
  al 50% darebbe un altro gradiente. Clipping globale, NorMuon e AdamW, schedule e azzeramento una volta per
  aggiornamento; il passo si ferma se trova gradienti prima del primo forward. La diagnostica misura i gradienti
  accumulati prima del clipping e l'aggiornamento complessivo. Checkpoint, warmup, valutazioni e cadenza diagnostica
  restano sui passi assoluti del piano; la precisione segue il §26.5 (sonda in ogni microbatch, valutazioni fp32).
- **Registri e ripresa:** una riga di `passi.jsonl` per aggiornamento, con esempi e token dell'intero lotto,
  `token_supervisionati` e `microbatch` (posizioni nel lotto, esempi, lunghezza, t_i, peso, loss); `consumati.tsv`
  nell'ordine del piano, perché il riordino resta dentro il passo. Un'interruzione fra i microbatch lascia il passo
  senza riga, coppie né checkpoint; la ripresa riparte dall'ultimo checkpoint e rifà il passo.
- **Verifiche sul Mac** (`tests/test_accumulo.py`, modelli piccoli veri C3, CPU):
  - divisione uguale a quella registrata dal 32264 su S1 e a `dividi_microbatch` del §26 su casi casuali con pareggi;
    pesi uguali a quelli del 32264 (71 e 46 token); denominatore uguale a `chunked_ce`;
  - dallo stesso checkpoint, lotto fisico contro accumulato con token volutamente diversi (24 e 248), prodotti fp32 e
    bf16. Fuori dal trainer gli stessi calcoli danno bit per bit i gradienti catturati dal clipping del trainer, e il
    checkpoint dopo il passo è un solo clipping, `opt.step()` e `sched.step()` col gradiente catturato, bit per bit.
    Fisico e accumulato fanno lo stesso calcolo con forme diverse; il decoder è bf16 e su alcune CPU i suoi kernel
    dipendono dalla forma. Le soglie si misurano perciò sulla stessa macchina, per gruppo di tensori (AdamW, NorMuon,
    righe dei delimitatori) e grandezza (loss, gradiente prima del clipping, aggiornamento come differenza fra tensori,
    stati): 4 volte lo scarto del lotto fisico rifatto con righe senza label e padding in più (stesso gradiente in
    aritmetica esatta) o col gradiente perturbato di ±2⁻²³, non sotto 10⁻⁶ (2⁻⁷ per i delimitatori, sommati in bf16).
    Sul Mac (ARM) la loss resta entro 1,2·10⁻⁷, il gradiente entro 8·10⁻⁸ in AdamW e NorMuon e 2,4·10⁻³ nei
    delimitatori. Gli aggiornamenti restano entro 5,5·10⁻⁷ in AdamW e 0,9–1,1·10⁻² nelle matrici di NorMuon, con
    soglie 2,6·10⁻⁶ e 4–5·10⁻² (Polar Express in bf16). Sullo Xeon 4216 del cluster (job 32450) il lotto fisico con 4
    righe nulle e 24 posizioni in più si sposta già di 6–10·10⁻³. Lì l'accumulato resta entro 4,2–5,2·10⁻³ nel
    gradiente e 6,8·10⁻³ e 0,16–0,17 negli aggiornamenti di AdamW e NorMuon, con soglie 5–8 volte maggiori. Il job
    32433 con le soglie fisse tarate sul Mac era fallito per questo, con gli stessi controlli bit per bit conformi.
    Controlli negativi su entrambe le macchine: la media al 50% sposta il gradiente di 0,77–0,88, oltre 10 volte le
    soglie. Un aggiornamento permutato con la stessa norma per tensore dista 1,41 e supera la soglia di ogni gruppo
    (sul cluster quella di NorMuon è 0,75: lì il confronto fra tensori separa solo di un fattore 2);
  - lotto finale a un microbatch uguale bit per bit al percorso storico; ingresso ordinario 32/16 su 70 scene (lotti
    32, 32 e 6) e 50 scene (32 e 18 = 16 + 2) con registri, schedule, contatori, sonda e valutazioni;
  - interruzione fra i due microbatch del passo 1 (dopo il backward del primo, gradienti presenti) e ripresa: nessuna
    riga, coppia o checkpoint del passo incompleto, due tentativi, risultato uguale esattamente al run continuo;
  - collaudo d'integrazione simulato, descritto sotto: il passo integrato coincide bit per bit col B32A rifatto fuori
    dal trainer dallo stato originale.
- **Collaudo H100** (`config/runs/c3-mm1-mista-b32a-collaudo.json`): la ricetta del §26.5 con 32 esempi per passo,
  microbatch da 16, valutazione dopo il primo passo (1.751) e alla fine. Nel piano a 32 (stesso flusso) il lotto k
  unisce i minibatch 2k e 2k + 1 del 32194; il piano ha 1.803 aggiornamenti, l'ultimo da 12 esempi, e il passo 1.750 è
  il gruppo S1 del 32264 (minibatch 3.500 e 3.501). Lo stesso indice di passo non dà lo stesso learning rate: la
  schedule a 32 al passo 1.750 vale 2,388·10⁻³ della base, quella a 16 al passo 3.500 2,213·10⁻³ (+7,9%). Perciò
  `slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara` scrive lo stato del passo 3.500 come checkpoint del passo
  1.750 con gli ottimizzatori invariati, compresi momenti, contatori (3.500) e learning rate dei gruppi (quello del
  passo 3.500, usato dal 32264). La schedule passa al passo 1.750 di 1.803 (`last_epoch`, `_step_count`, `_last_lr`).
  `consumati.tsv` ha le coppie del piano a 32 con gli esempi del 32194 nello stesso ordine; `passi.jsonl` ha righe
  ricostruite (esempi, secondi e ora dei due passi del 32194, senza loss né misure); la provenienza va in
  `origine-passo-001750.json`. Il passo 1.750 usa così il learning rate del 32264 e dal 1.751 la schedule a 32;
  `slurm/train.sbatch` prosegue fino al passo 1.803. Il `confronto` mette il passo 1.750 accanto al B32A del 32264 su
  S1, con le tolleranze del §26.5 e il rumore fra le ripetizioni B32A. I microbatch (posizioni, pesi, t_i, lunghezze,
  posizioni elaborate) devono coincidere esattamente. Seguono learning rate dei passi 1.750 e successivi, microbatch di
  ogni passo, scelta registrata, consumati, stato finale con un aggiornamento per passo, precisione, valutazioni fp32 e
  aggiornamento riletto dai checkpoint 1.750 e 1.751. Il 32264 non ha salvato i tensori: sulla GPU l'aggiornamento si
  confronta per norme di gruppo, mentre il confronto fra tensori è quello della CPU, sopra.
- **Esito H100** (commit `9bfb294`; job 32450 test, 32451 prepara, 32452 training su H100 NVL, 32453 confronto; tutti
  conformi, artefatti in `rapporti/b32a-integrazione-32450-32453/`). Passo 1.750 contro il B32A del 32264 su S1:
  - microbatch identici: posizioni, lunghezze 310 e 429, t_i 71 e 46, pesi 0,6068 e 0,3932, 11.824 posizioni elaborate;
  - loss 0,15796606650209832, uguale bit per bit al B32A del 32264 (stessa in tutte e tre le ripetizioni); B32F dista
    2,1·10⁻⁴;
  - norma prima del clipping 0,61313 contro le ripetizioni 0,61277–0,61362: scarto 1,0·10⁻⁴, ampiezza fra ripetizioni
    1,4·10⁻³;
  - norme del gradiente per gruppo entro 2·10⁻⁵ (principale) e 1–8·10⁻⁴ (proiettori 8 e 16, proiettori insieme,
    delimitatori), contro un rumore fra ripetizioni di 3,8·10⁻³–1,7·10⁻²;
  - norme dell'aggiornamento per gruppo entro 5·10⁻⁶–3·10⁻⁴, contro un rumore di 2,6–4,2·10⁻².
  Learning rate del passo 1.750 uguale al passo 3.500 del 32194 (AdamW 2,2127·10⁻⁶, NorMuon 2,6552·10⁻⁵); dal 1.751
  quello della schedule a 32 (AdamW 2,2987·10⁻⁶). Il trainer ha fatto 53 aggiornamenti in un tentativo, 52 con due
  microbatch e l'ultimo con uno da 12 (105 microbatch). Lo stato finale è al passo 1.803, con 3.553 aggiornamenti degli
  ottimizzatori (3.500 + 53). Consumati con gli esempi del 32194 nello stesso ordine, valutazioni 1.751 e 1.803 coi
  prodotti fp32. Mediana 0,77 s per passo, picco di memoria 43,6 GB. Il confronto con le coppie del 32194 (loss
  pesata sui token) è descrittivo: 6,6·10⁻⁴ al primo passo, poi gli stati divergono.
- **Limiti aperti:** sulla GPU l'aggiornamento si confronta per norme di gruppo, perché il 32264 non ha tensori. Il
  passo 1.750 usa per costruzione il learning rate ereditato dal passo 3.500 del piano a 16. I contatori degli
  ottimizzatori partono da 3.500 nel piano a 32, quindi la correzione del bias di AdamW è quella di 3.500 passi. Le
  righe 0–1.749 di `passi.jsonl` sono ricostruite. Sulla CPU del cluster il decoder bf16 rende il confronto per
  tensori di NorMuon poco selettivo; quello stretto è sul Mac.

## 27. Coda di padding del collator su H100 (via libera di Davide del 2026-12-07)

Il commit `50b1afa` (correzioni della revisione `0512c18`) fa proseguire le posizioni nella coda di padding delle righe
con un solo esempio (`PackedCollator`, quindi la `collate` del trainer F1). Prima la coda ripartiva da 0: transformers
la vedeva come un documento in più e, con `sdpa`, costruiva in ogni lotto con righe di lunghezza diversa due maschere
dense, globale e a finestra, passate a tutti i 48 layer del decoder. Nel collaudo 32264 il decoder usava infatti
`_scaled_dot_product_cudnn_attention` con la maschera in tutti i 48 layer, in RIF e in MISTA. Su CPU le due code danno
la stessa loss (differenza 0; rapporto `correzioni-revisione-0512c18-50b1afa`, prova 7). Questo collaudo breve misura su
H100 kernel, tempo, memoria e differenze numeriche. Code, misure, tolleranze e letture sono registrati qui e in
`src/limite_vl/f1_coda.py` (`CRITERIO`) prima del job; strumenti in `scripts/f1_coda.py`, test in
`tests/test_f1_coda.py`. Il trainer non cambia; il riservato resta chiuso e i checkpoint in sola lettura.

- **Stato e minibatch:** quelli del §26, cioè config registrata di C3, stato del passo 3.500 del run 32194 e minibatch
  reali 3.500-3.507 da 16 esempi, uguali alla verifica 32263.
- **Code:** STORICA, posizioni della coda da 0 (collator fino al `0512c18`: run 32162-32224 e collaudi dei §25-26);
  NUOVA, posizioni che proseguono (dal `50b1afa`). I lotti si costruiscono una volta con la `collate` del trainer; la
  STORICA cambia le sole `position_ids` della coda (`posizioni_riga`). `input_ids`, label, pixel e posizioni dei token
  reali sono gli stessi tensori.
- **Precisioni:** RIF (quella dei run storici) e MISTA (§26). Violetto è in BF16 in entrambe.
- **GQA.** Violetto ha 10 teste di query e 2 di chiave e valore (copia MLX locale; il collaudo le rilegge dalle forme).
  Con una maschera esplicita transformers 5.6.2 non usa la GQA nativa di `sdpa` (`use_gqa_in_sdpa` richiede
  `attention_mask is None`): ripete K e V su tutte le teste (`repeat_kv`) e nel backward somma i gradienti del gruppo in
  bf16 fuori dal kernel. Con la coda NUOVA il kernel riceve `enable_gqa=True`. Sul Mac, col C3 piccolo (2 teste di query,
  1 di chiave e valore), il forward è identico bit per bit fra le code e i gradienti dell'adapter differiscono di
  1,46·10⁻² relativo, in modo deterministico (0 fra ripetizioni della stessa coda, con 1 e con 4 thread). Con la stessa
  gestione della GQA nelle due code la differenza è 0. Sulla sola `sdpa` in bf16, contro il float64, i due backward
  hanno errori dello stesso ordine (dk 4,8·10⁻³ e 5,3·10⁻³, dv 3,9·10⁻³ e 4,6·10⁻³).
- **Misure**, in un'unica allocazione GPU:
  1. esame su un passo completo per precisione e coda (minibatch 3.500): chiamate di `scaled_dot_product_attention` nel
     decoder (maschera, forma, dtype e byte; `is_causal`) e operatori aten di attenzione nel forward del decoder e nel
     backward;
  2. confronto numerico per minibatch dallo stesso stato, 3 ripetizioni alternate per coda: loss, norma prima del clip,
     gradienti e aggiornamenti dei proiettori col rumore fra ripetizioni; maschere di ogni minibatch;
  3. due controlli in MISTA con la stessa gestione della GQA nelle due code (K e V ripetuti, come la STORICA), 2
     ripetizioni: col kernel di default (`stessa_gqa`) e con `EFFICIENT_ATTENTION` imposto (`stessa_gqa_stesso_kernel`);
     separano la parte della differenza che viene dalla GQA da quella che viene dal kernel; un errore si registra senza
     fermare il collaudo;
  4. tempi di passi completi come nel §26 (2 passi di riscaldamento, 5 giri sugli 8 minibatch, code ruotate per giro e
     minibatch), per precisione, e picco di memoria allocata.
- **Controlli tecnici:** stato, config e minibatch registrati; lotti uguali al run; coda NUOVA uguale alla `collate`
  del trainer; code diverse solo nelle posizioni della coda; una chiamata di attenzione per layer; maschere dense con la
  STORICA dove una riga ha la coda e nessuna con la NUOVA (righe entro la finestra di 1.024), con la causale implicita;
  RIF con la coda STORICA riproduce il passo 3.500 del run (loss entro 10⁻³, norma entro 10⁻² relativi); loss e
  gradienti finiti; tempi completi.
- **Lettura registrata:**
  - guadagno per precisione = tempo per passo STORICA − NUOVA (mediane dei giri), distinguibile se supera la
    variabilità maggiore delle due code;
  - loss equivalente se in ogni minibatch e precisione la differenza fra le code (mediana sulle coppie di ripetizioni) è
    ≤ 10⁻³ della loss, la tolleranza con cui un job riproduce la loss del run;
  - gradienti, aggiornamenti, kernel, GQA e controlli descrittivi, con il rumore fra ripetizioni e la differenza
    RIF − MISTA del §26 come scala;
  - proposta: la coda nuova resta per i training successivi se la loss è equivalente in entrambe le precisioni e i
    gradienti sono finiti, altrimenti si torna alla storica in attesa di una diagnosi. Decide Davide.
- **Catena:** verifica CPU (`slurm/f1_coda_verifica_cpu.sbatch`: `tests/test_f1_coda.py` col suo collaudo finto, test
  di coda, adapter e TF32, del §26 e del trainer senza i collaudi simulati storici; poi `scripts/f1_coda.py verifica`,
  che scrive `lotti.json`), poi collaudo GPU (`slurm/f1_coda_collaudo.sbatch`, `afterok`, `--kill-on-invalid-dep=yes`).
  Uscite in `outputs/f1-coda/`; durante la catena il clone sul cluster non si aggiorna.

### 27.1 Esito (job 32324-32325)

Verifica 32324 conforme: 10/10 controlli e 230 controlli dei test, 7 min 58 s. Collaudo 32325 conforme: 18/18 controlli,
5 min 9 s, H100 NVL `23fa2f27…` (quella dei run 32162-32224 e del collaudo 32264). Commit `4a5ab8a`, albero sporco solo
per le righe del ledger (diff riprodotti sul Mac). RIF con la coda STORICA riproduce il passo 3.500 del run 32194 (loss
identica, norma entro 6,9·10⁻⁵). Rapporto: `rapporti/f1-coda-32324-32325/` sul Mac.

- **Maschere e kernel:** STORICA con 2 maschere bool `[16, 1, 414, 414]` in 48 chiamate su 48 e K e V ripetuti su 10
  teste; NUOVA senza maschera, `is_causal` ed `enable_gqa` con 2 teste. In tutte e quattro le combinazioni il decoder
  usa `_scaled_dot_product_cudnn_attention` in forward e backward.
- **Tempi e memoria** (mediane di 5 giri, batch 16): RIF 920,1 → 903,9 ms per passo (−1,76%, variabilità 8,9 ms),
  MISTA 351,9 → 336,6 ms (−4,36%, variabilità 6,3 ms), picco −1,67 GiB in entrambe. Ogni giro della NUOVA è più breve
  di ogni giro della STORICA.
- **Numeri dallo stesso stato:** loss diversa fra le code dello 0,017-0,85% (RIF) e dello 0,29-3,65% (MISTA), identica
  fra ripetizioni della stessa coda. Gradienti dei proiettori diversi del 2,9-8,1% e del 3,5-17,4% (rumore ≤ 1,1%);
  aggiornamenti del 4,9-8,5% (rumore 2,1-5,0%). Sono differenze più piccole di quelle fra RIF e MISTA del §26.4.
- **Controlli (MISTA):** con la stessa GQA le differenze restano quelle normali, quindi su H100 la GQA non conta. Con la
  stessa GQA ed `EFFICIENT_ATTENTION` imposto la loss coincide bit per bit in tutti gli 8 minibatch e i gradienti
  differiscono al livello del rumore. La differenza viene dalla strada del kernel cuDNN con e senza maschera. La loss
  del kernel efficient non è più vicina a nessuna delle due strade cuDNN (4 minibatch su 8 ciascuna).
- **Lettura registrata:** loss non equivalente (3,65·10⁻² > 10⁻³), quindi **coda STORICA in attesa di una diagnosi**.
  Dal `50b1afa` il collator usa già la NUOVA. Proposte del rapporto: seguire la lettura (STORICA, anche come opzione di
  default), una diagnosi breve contro l'attenzione in float32, oppure la NUOVA per i training da zero con la precisione
  mista. Decide Davide.

### 27.2 Diagnosi: quale strada cuDNN è più accurata (via libera di Davide del 2026-12-08)

Il collaudo 32325 ha trovato la loss diversa fra le code fino a 3,65·10⁻² relativo. La differenza viene dalla strada del
kernel cuDNN con e senza maschera, ma dal collaudo non si sa quale delle due sia più accurata. La diagnosi lo misura
contro un riferimento più preciso, dallo stesso stato e sugli stessi minibatch. Protocollo, regola e proposta sono
registrati qui e in `src/limite_vl/f1_coda.py` (`CRITERIO_DIAGNOSI`) prima del job; il trainer non cambia.

- **Stato, minibatch e lotti:** quelli del §27 (passo 3.500 del run 32194, minibatch 3.500-3.507 da 16 esempi, coda
  STORICA e NUOVA sugli stessi tensori). Precisioni RIF e MISTA, cioè anche la precisione mista dei training successivi.
- **Strade**, per precisione e minibatch, 3 ripetizioni con l'ordine ruotato:
  - STORICA e NUOVA col kernel scelto da PyTorch (cuDNN nel collaudo 32325);
  - STORICA_F32 e NUOVA_F32, riferimento della stessa coda: in ogni chiamata di attenzione del decoder q, k e v passano
    da bf16 a float32, il calcolo usa il kernel MATH e la GQA si fa dentro il kernel (anche con la maschera), poi
    l'uscita torna in bf16. TF32 spento; encoder, proiettori, resto del decoder, loss e ottimizzatori invariati;
  - contesto: STORICA col kernel `EFFICIENT_ATTENTION` imposto, 2 ripetizioni; un errore si registra senza fermare la
    diagnosi.
- **Sul Mac**, col C3 piccolo: il riferimento dà loss e gradienti identici nelle due code; le strade bf16 se ne
  discostano (gradienti 3,8·10⁻² e 4,3·10⁻²).
- **Distanze dal riferimento della stessa coda:** loss |l − l_rif| / |l_rif|, gradienti dei proiettori come norma della
  differenza relativa alla norma del riferimento; mediane sulle coppie di ripetizioni.
- **Controlli tecnici:**
  - collaudo 32325 registrato (sha256 di `collaudo.json`);
  - kernel del decoder e maschere delle strade di default uguali al collaudo;
  - riferimento in float32 col kernel MATH: 48 chiamate per forward con q in float32, GQA nel kernel, nessun kernel fuso
    nel decoder né nel backward, TF32 spento;
  - operatori dell'encoder invariati nel riferimento;
  - riferimento coerente fra le code (loss entro 10⁻⁵ relativo in ogni minibatch e precisione);
  - loss e gradienti finiti, learning rate invariati, passo 3.500 del run riprodotto in RIF con la coda STORICA.
- **Lettura registrata:**
  - per precisione, mediane sugli 8 minibatch delle distanze: NUOVA più vicina se la sua mediana è minore per la loss e
    per i gradienti, STORICA più vicina se è minore la sua per entrambe, altrimenti nessuna;
  - complessiva: lo stesso verdetto nelle due precisioni, altrimenti nessuna;
  - proposta: STORICA più vicina → coda STORICA per i training successivi; NUOVA più vicina o nessuna → coda NUOVA per i
    training successivi, con la STORICA per i confronti con i run storici; riferimento incoerente o valori non finiti →
    diagnosi non conclusiva e resta la STORICA. Decide Davide;
  - descrittivi: minibatch con la NUOVA più vicina, rumore fra ripetizioni, aggiornamenti, kernel efficient contro il
    riferimento, loss uguali al collaudo 32325.
- **Catena:** verifica CPU (`slurm/f1_coda_verifica_cpu.sbatch`, ora con la diagnosi finta nei test), poi diagnosi GPU
  (`slurm/f1_coda_diagnosi.sbatch`, `afterok`, `--kill-on-invalid-dep=yes`). Uscite in `outputs/f1-coda/`; durante la
  catena il clone sul cluster non si aggiorna.

### 27.3 Esito della diagnosi (job 32326-32327)

Verifica 32326 conforme: 10/10 controlli e 244 controlli dei test, 10 min 27 s. Diagnosi 32327 conforme: 19/19
controlli, 4 min 11 s, H100 NVL `23fa2f27…`. Commit `c325e45`, albero sporco solo per le righe del ledger (diff
riprodotti sul Mac). Loss di default uguali al collaudo 32325 in 32/32 casi; passo 3.500 del run riprodotto (loss
identica, norma entro 4,2·10⁻⁵). Rapporto: `rapporti/f1-coda-diagnosi-32326-32327/` sul Mac.

- **Riferimento:** 48 chiamate per forward in float32 col kernel MATH, GQA nel kernel, nessun kernel fuso, TF32 spento,
  encoder invariato; loss e gradienti identici nelle due code e fra ripetizioni.
- **Distanze dal riferimento** (mediane sugli 8 minibatch; loss relativa, gradienti dei proiettori):

  | Precisione | Loss S | Loss N | Gradienti S | Gradienti N | N più vicina (loss; gradienti) | Verdetto |
  | --- | --- | --- | --- | --- | --- | --- |
  | RIF | 0,65% | 0,42% | 4,56% | 5,03% | 5/8; 2/8 | nessuna |
  | MISTA | 0,73% | 0,29% | 5,65% | 4,22% | 6/8; 7/8 | NUOVA |

  Il kernel efficient sta a distanze dello stesso ordine (loss 0,46% e 0,80%, gradienti 4,2% e 6,3%). La differenza di
  3,65·10⁻² fra le code del minibatch 3.502 in MISTA viene soprattutto dalla STORICA (4,06% dal riferimento, contro lo
  0,56% della NUOVA).
- **Lettura registrata:** verdetto complessivo **nessuna**, quindi **coda NUOVA per i training successivi**, con la
  STORICA per i confronti coi run storici. Il collator la usa già dal `50b1afa`. Decide Davide.
- **Descrittivo, non previsto dal protocollo:** con la NUOVA i gradienti sono identici fra ripetizioni in 30 casi su 32
  (collaudo e diagnosi; negli altri ≤ 1,8·10⁻⁴), con la STORICA variano dello 0,05-1,2%. Anche il kernel efficient con
  la maschera è deterministico: il rumore viene dal backward cuDNN con la maschera esplicita.

### 27.4 Decisione: coda NUOVA, con la STORICA come opzione (Davide, 2026-12-08)

Dopo il §27.3 Davide adotta la coda NUOVA per i training successivi e chiede un'opzione per la STORICA, per i confronti
coi run storici.
- **Collator:** `PackedCollator(max_len, coda=...)`, con `CODA_NUOVA` ("nuova", il default) e `CODA_STORICA`
  ("storica"). Con la STORICA la coda riparte da 0 anche nelle righe con un solo esempio, come nel collator fino al
  `50b1afa`. Le righe con più esempi impacchettati sono uguali con le due code. Una coda sconosciuta è un errore.
- **Trainer:** formato `limite-vl-f1/7`, uguale a F1/6 più il campo obbligatorio `coda` ("nuova" o "storica"). Il
  manifest del run registra la coda effettiva in `coda_collator`.
- **Formati precedenti:** usano sempre la STORICA (`coda_del_collator`), come gli altri campi assenti che valgono il
  comportamento originale. È la coda con cui sono stati eseguiti i loro run: dal `50b1afa` a questa modifica il ledger
  non registra training. Le 28 config registrate, compresa la ricetta di C3, restano quindi nelle condizioni dei
  loro run.
- **Nuove ricette:** dichiarano `"coda": "nuova"` col formato `limite-vl-f1/7`; `"storica"` serve solo per un confronto
  stretto con un run storico, per esempio un secondo seme di C3.
- **Altri chiamanti:** il default resta la NUOVA, come dal `50b1afa`: `collate` del trainer chiamata senza coda, flusso
  impacchettato di `stream.py`, valutazioni e collaudi. La generazione delle predizioni nel trainer non passa dal
  `PackedCollator`.

## 28. Algebra dal grafico: primo pilota su C3 (incarico di Davide del 2026-12-13)

Domanda: quando Violetto risolve un problema dalle premesse scritte, quanto spesso C3 risolve lo stesso problema
ricavando le premesse dalla figura? La risposta segue un cambiamento matematicamente rilevante della figura? Quanto costa
ciascuna condizione in inferenza? È un pilota di sviluppo sul checkpoint esistente: C3, run 32194, passo 3.605, in sola
lettura. Corpus definitivi, dimensioni, mix, fonti pubbliche e replay testuale restano aperti. Codice: generatore
`src/limite_vl/algebra_grafico.py`, verifica indipendente `algebra_grafico_verifica.py`, correttore
`algebra_grafico_correttore.py`, job `scripts/algebra_grafico.py` e `slurm/algebra_grafico_*.sbatch`, test
`tests/test_algebra_grafico.py`. Revisione di partenza `85824c0`. synth e pilota1 non cambiano. Il riservato resta chiuso.

### 28.1 Istanze

- **Grafici.** Una parabola e una retta sul piano di synth: R = 6, grafici per |x|, |y| ≤ 7, 600 campioni, colori di
  synth. La parabola è determinata dal vertice V(h, k) e da un punto P con xP ≠ h. Così a = (yP − k)/(xP − h)², con
  a ∈ {±1/4, ±1/2, ±1, ±2}. La retta è determinata da due punti A e B con ascisse distinte e pendenza
  m ∈ {±1/2, ±1, ±2, ±3}.
- **Punti segnati.** I quattro punti hanno una lettera e coordinate intere entro le tacche. Non stanno mai
  nell'origine, mai con ascissa −1 (l'unica tacca senza numero, vedi sotto) e mai a meno di 2,5 unità fra loro. Un punto
  di un grafico non sta sull'altro.
- **Intersezioni.** Due intersezioni reali distinte e irrazionali: il discriminante di f − g non è il quadrato di un
  razionale, quindi le ascisse non si leggono dal disegno. Le intersezioni distano almeno 0,6. Somma = 2h + m/a e
  prodotto = h² + (k − c)/a (Viète), calcolati esatti in `Fraction`, con denominatore ≤ 2 e modulo ≤ 30. Nel lotto 12
  basi hanno entrambe le intersezioni nel tratto disegnato e 12 ne hanno una fuori. Al più 6 basi hanno il gold
  algebrico non intero.
- **Nomi, lettere e stile.** Le lettere vengono da synth.LETTERS senza F e G (i nomi dei grafici) e senza V, che compare
  solo nel controllo, dove segna il vertice. f e g vanno a caso a parabola e retta. Lati di 512-640 pixel, multipli di
  32. Caratteri di 13-16 pt, tacche 3 pt in meno, cioè ≥ 10 pt invece degli 8-9 storici. Tratto 1,0-2,2, DejaVu Sans o
  Serif. Le tacche hanno il numero a ogni unità tranne x = −1, dove si sovrapporrebbe al −1 dell'asse y. Niente «O».
  Lettere e nomi stanno nel primo posto libero da testi, marcatori, grafici, assi e bordo; se non c'è posto la scena si
  scarta.
- **Identità.** `digest_geometria` è lo sha256 della forma di pilota1.instance: la coppia non ordinata delle formule,
  con int dove il valore è intero e float 0,5 e 0,25 come synth (altrimenti «p/q», assente da synth). Non dipende da
  chiave, nomi, lettere, colori e stile, ed è confrontabile con gli indici del pilota e di synth. `digest_problema`
  aggiunge i punti segnati col loro ruolo.

### 28.2 Lotto, domande e coppie

- **Basi.** 24 istanze di base. La base 0 è il controllo noto f(x) = (x − 1)² − 4, g(x) = 2x − 1, con V(1, −4),
  P(4, 5), A(0, −1) e B(2, 3): somma 4, prodotto −2. Le altre vengono dalle chiavi `algebra-grafico/base-<i>`
  (synth.rng_for), nell'ordine. Una chiave entra se l'istanza supera vincoli, verifica (§28.3) e quote e se la sua
  geometria non è già vista o riservata (§28.4).
- **Domande**, in inglese:
  - lettura, uguale al compito coords del pilota: «What are the coordinates of point X?», su uno dei quattro punti, a
    turno;
  - somma sulle basi pari, prodotto sulle dispari: «What is the {sum|product} of the x-coordinates of the intersection
    points of the graphs of f and g? Treat f and g as functions defined for all real x, including any intersection
    outside the plotted area.»
- **Coppie controfattuali.** 8 coppie, una per ciascuna delle basi 0-7. La variante cambia un solo fatto, l'ordinata di
  un punto segnato: domanda identica, gold diverso. Si prende la prima ordinata valida, dalla più vicina. I tipi:
  - pendenza: si sposta B, con A sull'asse y, quindi cambia solo m. Basi 0 e 2. Nel controllo B diventa (2, 1):
    pendenza 1, somma 3, prodotto ancora −2;
  - apertura: si sposta P, quindi cambia solo a. Basi 1, 3, 4 e 6;
  - vertice: si sposta V, quindi cambiano k e a. Basi 5 e 7.
  Lettere, nomi e stile restano quelli della base. La domanda di lettura della coppia chiede il punto spostato: anche le
  letture formano coppie con domanda identica e gold diverso.
- **Conteggi:**
  - istanze e rese: 24 basi + 8 varianti = 32 istanze, una figura ciascuna;
  - domande: 64, cioè 32 di lettura, 16 di somma e 16 di prodotto;
  - coppie: 16, cioè 8 di lettura, 4 di somma e 4 di prodotto;
  - generazioni: 192 nelle tre condizioni.
- **Prova tecnica.** 6 istanze dalle chiavi `algebra-grafico/prova-<i>`, con geometrie diverse da quelle del lotto e le
  tre domande ciascuna. Servono solo a scegliere il budget.
- **Premesse trascritte.** Per il controllo: «f is a parabola with vertex V(1, -4) that also passes through P(4, 5). g
  is a line through A(0, -1) and B(2, 3).» Senza equazioni, metodo né risposta.
- **Soluzione breve verificabile**, registrata coi numeri intermedi: coefficienti, f − g, discriminante, somma e
  prodotto.

### 28.3 Verifica prima dell'inferenza

- **Gold in due modi.** Il primo è lo stato esatto del generatore: coefficienti in `Fraction`. Il secondo sono le
  premesse ricostruite dal solo layout disegnato (`algebra_grafico_verifica.ricostruisci`, che non legge la specifica):
  - scala di ciascun asse dai riquadri delle tacche e dai numeri scritti, con i minimi quadrati: residuo ≤ 0,02 unità e
    zero sugli assi disegnati;
  - marcatori a coordinate intere entro 0,05, su una tacca col suo numero o su un asse;
  - lettera assegnata al marcatore più vicino, con 12 pixel di margine sul secondo;
  - retta e parabola riconosciute dai tracciati disegnati, con residuo ≤ 0,75 pixel;
  - punto su un grafico entro 1,2 pixel, e a più di 6 dall'altro;
  - vertice all'estremo della quadratica entro 1,5 pixel;
  - nome assegnato al grafico più vicino, con 10 pixel di margine.
  Da queste premesse si ricalcolano a, h, k, m, c, somma, prodotto e coordinate, e si confrontano col generatore e con
  la soluzione registrata.
- **Leggibilità alla risoluzione nativa:**
  - marcatori ad almeno 2 token (64 pixel) l'uno dall'altro, con diametro ≥ 8 pixel;
  - lettere alte ≥ 14 pixel e numeri ≥ 12, lettere che non toccano i grafici;
  - numeri delle coordinate usate nella soluzione non attraversati dai grafici;
  - synth_check.renderer_violations: testi sovrapposti, testo su marcatore, testo fuori, testo piccolo, marcatori
    tagliati;
  - centro di ogni marcatore scuro nei pixel.
- **Preprocessing.** Le patch del processore alla risoluzione nativa (exact_patches), ricomposte, sono uguali
  all'originale. L'immagine neutra ha la stessa griglia di patch.
- **Scarti.** Un caso illeggibile o discorde si scarta col motivo, contato nel manifest, e il flusso delle chiavi
  prosegue. Il controllo e la sua variante usano il primo stile, fra le chiavi `controllo-stile-<j>`, con cui passano
  entrambi.
- **Rilettura.** `verifica` rilegge il pacchetto dai file e ripete i controlli.
- **Ingressi separati.** `ingressi.jsonl` ha solo id, condizione, immagine e testo; chiave, istanze, layout e manifest
  stanno in file separati. ID opachi (limite_vl.cieco) in ordine mescolato, con le due varianti di una coppia a distanza
  ≥ 2.

### 28.4 Geometrie già viste e riservato

- **Escluse dalla composizione** le geometrie function:
  - di tutte le scene del corpus synth v4 (train, test e coppie), dalle specifiche negli shard;
  - delle coppie del pilota (addestramento, sviluppo e riservato). Di sviluppo e riservato si leggono solo gli sha256
    delle istanze, come in f1_mix.pilota_impronte.
  Il controllo noto entra comunque e la sua esposizione si riporta.
- **Esposizione a C3.** Si controllano le scene della selezione di addestramento `data/f1/mm-1` (una epoca nel run
  32194): scene del corpus, anche come elenco, e coppie del pilota. Per ogni istanza si riportano anche la parabola e la
  retta già viste singolarmente da C3.
- **Non controllabili:** il pretraining testuale di Violetto; i grafici dei dati multimodali, che sono grafici a barre
  e linee e non funzioni.

### 28.5 Condizioni d'inferenza

Stessi ID e stesse domande nelle tre condizioni. Contratto `f1-prefill-vuoto`: il prompt finisce con `<think></think>`,
col system prompt canonico di Violetto («Please reason step by step, and put your final answer within \boxed{}»).
Stesse istruzioni ovunque, greedy, batch 1, arresto su EOS o al limite, stesso budget per compito.

| Condizione | Modello | Ingresso |
|---|---|---|
| Figura | C3, encoder SigLIP2 BF16, proiettori FP32 (config della condizione BF16, sha256 del §25) | figura e domanda |
| Neutra | C3, come sopra | immagine bianca della stessa dimensione (stessa griglia) e domanda |
| Trascritta | Violetto congelato, lo snapshot del decoder di C3, senza encoder | «premesse\n\ndomanda», senza immagine |

- **Controlli.** A inizio e fine job si controllano sha256 e data dell'adapter e l'architettura del checkpoint
  (riferimento di f1_encoder_bf16: `8b5e5c19…`). Poi config di C3 e della condizione BF16, precisione di encoder,
  proiettori e decoder, uguaglianza del decoder di C3 con Violetto caricato a parte, digest del lotto e dei correttori
  registrati. I prompt effettivi si salvano per condizione e compito.
- **Registrato per generazione:** testo e token grezzi, risposta estratta (nel punteggio), arresto, token del prompt e
  generati, tempo totale e tempo al primo token (sincronizzazione CUDA a ogni passo). Una generazione breve per
  condizione, non registrata, scalda la GPU. Le tre condizioni si alternano per ID.
- **Regola del budget**, fissata prima della prova tecnica. I gruppi sono lettura, e somma e prodotto insieme. Per
  ciascun gruppo, M è il massimo dei token generati con arresto su EOS nella prova (limite 2048), sulle tre condizioni.
  Il budget è il primo valore della scala 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096 non minore di
  1,5·M e del minimo del gruppo: 64 per la lettura, 256 per l'algebra. Le uscite al limite della prova si riportano.

### 28.6 Correttore e letture registrate

- **Risposta finale:** la regola del pilota 1 (`pilota1_correttore.finale`). Testo dopo l'ultimo `</think>`; contenuto
  dell'ultimo `\boxed{}`, altrimenti la prima riga non vuota.
- **Lettura:** correttore coords del pilota.
- **Somma e prodotto:** un solo razionale esatto (intero, decimale finito, «p/q» o `\frac`), dopo l'ultimo «=» o
  l'ultimo « is », confrontato in `Fraction`. Conta solo la risposta finale: una soluzione corretta più breve vale come
  quella registrata.
- **Esiti:** corretto, errato, non interpretabile, mancante. Fra i non interpretabili si separano «senza risposta
  finale» e «formato».
- **Numero principale.** Fra i problemi algebrici risolti nella condizione trascritta, quanti sono risolti anche nella
  figura (numeratore e denominatore).
- **Altre letture:**
  - il caso inverso;
  - la neutra come controllo dei prior;
  - sulle coppie controfattuali, le coppie con entrambe le risposte corrette per condizione. Nella neutra le due
    varianti hanno lo stesso ingresso, quindi al più una è corretta. Si contano anche le coppie in cui la risposta della
    figura cambia;
  - la lettura come diagnosi del passaggio percettivo.
- **Esposizione.** Troncamenti ed errori di formato si contano a parte. I denominatori sono piccoli: si riportano
  conteggi, senza inferenza statistica.
- **Costo** per condizione e gruppo di compiti: token del prompt (immagine compresa), token generati, tempo al primo
  token, tempo totale, token al secondo dopo il primo; GPU e picco di memoria.

### 28.7 Catena di job

1. CPU `slurm/algebra_grafico_prepara_cpu.sbatch`: test, `prepara` in `data/algebra-grafico/sviluppo-1`, `verifica`.
2. GPU `slurm/algebra_grafico_gpu.sbatch prova`: prova tecnica del budget, fuori dal lotto.
3. Registrazione prima della misura, in un commit: digest del lotto, budget e sha256 dei correttori in
   `config/algebra_grafico/sviluppo-1.json` e qui (§28.8).
4. GPU `slurm/algebra_grafico_gpu.sbatch inferenza`, poi CPU `slurm/algebra_grafico_punteggio_cpu.sbatch <job>`.

### 28.8 Registrazione prima della misura

Pacchetto e prova tecnica col commit `b12b9ba`; correttore e config col commit che aggiunge questa sezione. Nessuna
predizione del lotto osservata prima della registrazione.

- **Pacchetto** (job 32727, CPU, conforme): `data/algebra-grafico/sviluppo-1`, digest del lotto
  `3a62cf5ee572924fb6d77bf76f6e7da5ecbecacb91d3f7b9c018a946fc12dc56`, della prova
  `89aecdad502ea90479604682c9c222289d594192036580cd312917295a6dcf61`. Conteggi:
  - istanze: 32, cioè 24 basi e 8 varianti, con 12 basi a intersezioni entrambe nella finestra e 12 con una fuori;
  - coppie: 16, di cui 8 di lettura, 4 di somma e 4 di prodotto;
  - domande: 64, di cui 32 di lettura, 16 di somma e 16 di prodotto, con 4 gold non interi;
  - ingressi: 192, con 15 immagini neutre;
  - prova tecnica: 6 istanze fuori dal lotto.
  Il manifest elenca 4741 scarti di composizione per motivo. I principali sono quota della finestra piena o intersezioni
  non reali (3317) e punti a meno di 2,5 unità (904). Fra gli altri ci sono leggibilità dei numeri d'asse (51) e
  geometrie escluse (10).
- **Sovrapposizioni controllate.** Geometrie function del corpus synth v4 (15.225 scene, 5.393 geometrie) e delle
  coppie del pilota (addestramento 3.600 scene; sviluppo 900 e riservato 1.800 istanze, solo sha256): 11.693 escluse.
  Nella selezione mm-1 di C3, 4.371 geometrie function viste. Nessuna istanza del lotto ha una geometria già vista o
  riservata, controllo compreso. Curve viste singolarmente da C3 in altre combinazioni: la parabola in 7 istanze, la
  retta in 12. Nel controllo `(x−1)²−4`, `2x−1` e nella sua variante C3 ha già visto singolarmente sia la parabola sia
  la retta.
- **Prova tecnica** (job 32728, H100 NVL, 886 s di generazione, limite 2048, 54 generazioni). Tutti i prompt finiscono
  con `<think></think>`. I controlli sono conformi: decoder di C3 uguale a Violetto su 599 tensori; encoder BF16,
  proiettori FP32 e decoder BF16; checkpoint invariato.
  - **C3** (figura e neutra) risponde con 1-2 token nell'algebra e 5-6 nella lettura, sempre chiusi da EOS e mai col
    `\boxed`. Nella neutra dà sempre `0` nell'algebra e 5 volte su 6 `(0,0)` nella lettura. Nella figura indovina 1
    lettura su 6 e 1 prodotto su 6; 4 delle 5 letture errate sono spostate di un'unità in una coordinata o in tutte e
    due.
  - **Violetto** (trascritta), algebra: 10 generazioni su 12 sono chiuse da EOS fra 891 e 1.769 token, tutte corrette.
    Nonostante il prefill vuoto ragiona per esteso, chiude un secondo `</think>` e scrive una soluzione col `\boxed`.
    Due prodotti arrivano al limite mentre scrivono la soluzione finale. In entrambi la derivazione prima del
    `</think>` contiene già il `\boxed` giusto, che il correttore non conta.
  - **Violetto, lettura:** 6 su 6 al limite. Ripete il punto dalle premesse, giudica la domanda banale e cerca un
    enunciato diverso («D is already given as (1,5). That seems trivial. Perhaps there is a missing condition»).
- **Budget** con la regola del §28.5. Lettura: M = 6, budget 64. Algebra: M = 1.769, 1,5·M = 2.653,5, budget 3.072.
  Nella prova nessuna lettura trascritta si chiude entro 2.048 token. Il budget di 64 non cambia quindi l'esito
  atteso e ne limita il costo. La lettura trascritta si riporta come troncata, non come errore di lettura.
- **Correttore, modifica prima della misura.** Nella prova il correttore della lettura (sha256 `813f1799…`, quello del
  manifest del pacchetto) dava due esiti impropri sulle derivazioni troncate di Violetto. Una prima riga che ripete due
  punti delle premesse risultava errata per contraddizione. Una prima riga col solo punto chiesto sarebbe risultata
  corretta senza risposta. La regola si allinea a quella dell'algebra: in un testo di più righe senza `\boxed` la
  prima riga vale solo se è una coppia di coordinate, col nome del punto al più; altrimenti «senza risposta finale».
  Le risposte di una riga di C3 e quelle col `\boxed` non cambiano. Con la nuova regola cambiano nella prova solo le 6
  letture trascritte, tutte «senza risposta finale». Test: 46 casi dall'esito noto. Registrati:
  `algebra_grafico_correttore.py` `906fc0a2268dd529a1167d4680bc6ee98e6116d11e4ada031be8385ed7f6a5fa` e
  `pilota1_correttore.py` `5fa78a31ba7d2ede7b31c329c796497860c70920e0ee02b9e1dfa1c5413a37e1`.
- **Config** `config/algebra_grafico/sviluppo-1.json`: pacchetto, digest del lotto, contratto `f1-prefill-vuoto`,
  budget `{lettura: 64, somma: 3072, prodotto: 3072}`, sha256 dei correttori, condizioni. `inferenza` e `punteggio` si
  fermano se il digest del lotto o i correttori non corrispondono.
- **Costo osservato nella prova.** C3: 0,08-0,29 s per generazione, tempo al primo token 0,045-0,16 s, prompt di
  319-480 token di cui 272-400 d'immagine. Violetto: 32,7 token/s, 27-63 s per generazione. Caricamento dei modelli:
  60 s.

### 28.9 Esito (job 32729-32731)

Test 32729 conforme, inferenza 32730 e punteggio 32731 col commit `5ecfd7b`, H100 NVL. Digest del lotto e correttori
verificati, checkpoint invariato, tutti i prompt chiusi da `<think></think>`. 192 generazioni in 1.416 s. Rapporto,
predizioni per ID e tavola delle coppie in `rapporti/algebra-grafico-32727-32731/` sul Mac; output in
`outputs/algebra-grafico/inferenza-32730` e `punteggio-32731` sul cluster.

| compito | figura (C3) | neutra (C3) | trascritta (Violetto) |
|---|---|---|---|
| lettura | 11/32 | 0/32 | 0/32: troncate a 64 token, senza risposta |
| somma | 0/16 | 0/16 | 16/16 |
| prodotto | 2/16 | 0/16 | 16/16, una al limite col `\boxed` finale giusto |

- **Numero principale:** fra i problemi algebrici risolti con le premesse trascritte, C3 ne risolve con la figura 2/32,
  cioè 0/16 somme e 2/16 prodotti. Nel caso inverso, 2/2.
- **Coppie controfattuali:**
  - figura: entrambe giuste 0/8 nell'algebra e 0/8 nella lettura;
  - trascritta: 8/8 nell'algebra;
  - neutra: 0/8 e 0/8;
  - la risposta della figura cambia in 2 coppie algebriche su 8 e in 7 di lettura su 8.
- **C3 non deriva.** Risponde con 1-2 token da cinque valori per compito: prodotti sempre negativi, fra −6 e −2. I due
  prodotti giusti (−4, −2) cadono in quell'intervallo. Il decoder è identico a Violetto. Con lo stesso prompt Violetto
  senza immagine ragiona per 891-3.072 token, mediana 1.138, e chiude col `\boxed` in 32 casi su 32. Con l'immagine C3
  risponde invece subito, anche con quella neutra (sempre `0`). Che la brevità venga dall'addestramento dei proiettori
  su risposte brevi è un'ipotesi, non una misura: fra le due condizioni cambiano sia l'ingresso visivo sia le premesse
  (§28.10).
- **Lettura approssimata.** 15 delle 21 letture errate sono spostate di un'unità, 11 solo in y. I punti sugli assi sono
  0/6: sull'asse y x = 0 è letto 2 in 4 casi su 4. Il vertice è letto 1 volta su 8. Nelle coppie di lettura la risposta
  segue lo spostamento in 7 su 8, nella direzione giusta, ma mai esatta in entrambe.
- **Lettura trascritta.** Non è una misura di lettura: Violetto ripete le coordinate dal testo e poi discute la domanda
  come mal posta.
- **Costo:**
  - C3: in media 0,09-0,25 s per risposta secondo condizione e compito; prompt di 303-480 token, di cui 256-400
    d'immagine.
  - Violetto sull'algebra: 41,6 s e 1.344 token per problema in media.
  - Stessa velocità di decodifica, circa 32 token/s. Picco di memoria 6,06 GB.
- **Prossimo passo proposto**, in sola inferenza sullo stesso lotto:
  - premesse lette da C3 (quattro punti per figura) e risolte da Violetto, per misurare la perdita dovuta alla sola
    percezione;
  - figura con `<think>` aperto, per vedere se C3 deriva.
  La scelta resta a Davide.

### 28.10 Chiavi, controllo del punteggio e condizione neutra_trascritta (incarico di Davide del 2026-12-14)

Revisione di partenza `40e6146`. Il pacchetto `sviluppo-1` resta com'è, con i digest del §28.8.

- **Chiavi della prova tecnica.** `componi` sceglie le istanze dal flusso delle chiavi `prova-<j>`, ma `prepara`
  esportava la posizione fra le sei accettate: «prova-5» per l'istanza che deriva da «prova-00342». Ora `componi`
  conserva la chiave all'accettazione (`chiavi_basi`, `chiavi_prova`, `chiave_stile_controllo`) e `righe_istanze` la
  porta fino a `istanze.jsonl`. Le chiavi del lotto erano già giuste e non cambiano. Le basi con un controfattuale di
  pendenza si rigenerano con `asse_y=True`. `chiavi` (CPU) recupera le chiavi della prova senza toccare il pacchetto.
- **Controllo del punteggio.** Prima di scrivere, `punteggio` confronta la config richiesta, il manifest dell'inferenza
  e le predizioni effettive (`corrispondenza_inferenza`). Controlla sha256 e contenuto della config, digest del lotto,
  correttori, condizioni, ID e il budget di ogni riga. Controlla anche che la generazione sia coerente con quel budget:
  EOS in coda, oppure arresto al limite con esattamente quel numero di token. Altrimenti rifiuta senza scrivere. Le
  nuove inferenze registrano lo sha256 delle predizioni.
- **Condizione neutra_trascritta.** C3 riceve la bianca della neutra e il testo integrale della trascritta, quindi
  vede le stesse premesse di Violetto. Domanda: C3 usa le premesse scritte quando è attivo anche il percorso visivo?
  Config registrata prima della misura: `config/algebra_grafico/sviluppo-1-neutra-trascritta.json`.
  - Ingressi: i 16 ID di somma e i 16 di prodotto del lotto. Per ogni ID, testo della riga trascritta e immagine della
    riga neutra di `ingressi.jsonl`; digest degli ingressi `56fc26a4…`.
  - Modello e decodifica: C3 al passo 3.605, encoder BF16, proiettori FP32, batch 1, greedy, contratto
    `f1-prefill-vuoto`, limite di 3.072 token, arresto su EOS o al limite. Correttore registrato del §28.8.
  - Riferimento: figura, neutra e trascritta dai grezzi archiviati del job 32730, con gli sha256 nella config.
  - Prima del job GPU, `nt-ingressi` controlla gli abbinamenti dei 32 ID e il digest. Controlla anche i prompt
    effettivi col processore di C3: una serie di token immagine lunga quanto la griglia, seguita dal testo integrale;
    in token, il prompt della trascritta del 32730 più l'immagine e i due delimitatori.
  - Lettura: confronti appaiati con la neutra (stesso modello e immagine, più le premesse) e con la trascritta (stesso
    testo, più il percorso visivo con l'immagine neutra); le otto coppie algebriche; troncamenti, token e tempi. La
    misura riguarda l'intero percorso con l'immagine neutra, non i soli proiettori.

**Esito (job 32770-32772, commit `3a89874`).** Rapporto e predizioni per ID in
`rapporti/algebra-grafico-nt-32770-32772/` sul Mac; output in `outputs/algebra-grafico/` sul cluster.

- **Verifiche** (32770, CPU, 2 min): 63 controlli conformi. Coi dati autentici il punteggio riproduce tabelle, coppie,
  costo e `per_id.jsonl` del 32731, byte per byte. Quattro copie con gli stessi ID vengono rifiutate senza output:
  - sha256 della config diverso;
  - una riga col budget 2048;
  - una generazione al limite troncata a 2048 token col budget 3072 dichiarato;
  - un'intera inferenza con config e righe a 2048.
- **Chiavi della prova tecnica** del pacchetto `sviluppo-1`, usate dal job 32728:

  | istanza | registrata | effettiva |
  |---|---|---|
  | ag1-prova-00 | prova-0 | prova-00081 |
  | ag1-prova-01 | prova-1 | prova-00093 |
  | ag1-prova-02 | prova-2 | prova-00110 |
  | ag1-prova-03 | prova-3 | prova-00191 |
  | ag1-prova-04 | prova-4 | prova-00223 |
  | ag1-prova-05 | prova-5 | prova-00342 |

  Ogni chiave rigenera la specifica archiviata (punti per ruolo, lettere, nomi, coefficienti, stile) e la stessa PNG.
  Fra le 343 chiavi tentate è l'unica a rigenerarla. La composizione rifatta dà le stesse 32 istanze del lotto con le
  stesse chiavi; lo stile del controllo viene da `controllo-stile-50`. Pacchetto e digest invariati (`3a62cf5e…`,
  `89aecdad…`).
- **Ingressi:** 32 abbinamenti conformi, digest registrato. Prompt effettivi conformi 32 su 32: 256-400 token
  d'immagine, poi il testo integrale; in tutto 382-526 token, cioè la trascritta più l'immagine e due delimitatori.
  Per i due ID coi prompt archiviati, il prompt è identico a quello della neutra col testo integrale e a quello della
  trascritta con l'immagine.
- **Misura** (32771, H100 NVL; punteggio 32772). Corrispondenza senza problemi sia per la nuova inferenza sia per il
  32730; gli esiti ricalcolati del 32730 sono uguali al 32731 in 96 righe su 96.

  | compito | neutra_trascritta (C3) | neutra (C3) | trascritta (Violetto) | figura (C3) |
  |---|---|---|---|---|
  | somma | 1/16 | 0/16 | 16/16 | 0/16 |
  | prodotto | 0/16 | 0/16 | 16/16 | 2/16 |
  | algebra | 1/32 | 0/32 | 32/32 | 2/32 |

  - Contro la neutra: un solo problema risolto in più (somma 2 per `YMCVK`), nessuno perso, 31 non risolti in
    entrambe. Contro la trascritta: 1 risolto in entrambe e 31 solo da Violetto.
  - Coppie algebriche: entrambe giuste 0/8 (Violetto 8/8). La risposta cambia fra le varianti in 1 coppia su 8.
  - Arresti: 32 su 32 chiusi da EOS dopo 1-3 token, nessuno al limite. I 31 errori sono risposte brevi, non
    derivazioni interrotte.
  - Le risposte sono interi piccoli, somme fra −4 e 10 e prodotti fra −12 e 24, diversi da quelli della figura
    (uguali in 1 caso su 32). Il `2` giusto è una delle risposte più frequenti, quindi è compatibile col caso.
  - Costo: prompt di 461 token in media; 0,13 s per risposta, 4,1 s in tutto, contro i 41,6 s per problema di
    Violetto.
- **Lettura.** Col testo identico, Violetto risolve 32 problemi su 32 ragionando per circa 1.344 token. Con l'immagine
  neutra davanti, C3 ne risolve 1 e risponde subito. Le premesse cambiano il valore della risposta rispetto alla neutra
  (sempre `0`), ma non il modo di rispondere, e non la legano al problema. L'effetto misurato è quello dell'intero
  percorso con l'immagine neutra: token del proiettore principale, reiniezione dei rami ausiliari dopo i blocchi 0 e 1,
  presenza e posizione dell'immagine. Quale parte produca la risposta immediata resta da stabilire. L'addestramento dei
  proiettori su risposte brevi è compatibile con l'esito, ma non è isolato. Per l'algebra dal grafico con C3 il primo
  ostacolo misurato non è la percezione: anche con le premesse esatte nel testo, C3 non deriva.
- **Raccomandazione** per la discussione. Finché C3 risponde in 1-3 token, nessun miglioramento della lettura può
  comparire nell'accuratezza finale; misurare prima la percezione (premesse lette da C3 e risolte da Violetto) servirebbe
  a poco. Conviene prima capire perché C3 abbandona il modo di ragionare di Violetto appena c'è un'immagine. La misura
  più economica che lo distingue è la stessa condizione neutra_trascritta col `<think>` aperto: sola inferenza, stesso
  lotto, stesso correttore.
  - Se C3 deriva e ritrova i risultati, la risposta breve è legata al prefill chiuso.
  - Se risponde ancora subito, il nodo è nell'addestramento del percorso visivo, e la scelta fra training, mix e replay
    testuale rientra nelle decisioni lasciate aperte.

  La scelta resta a Davide.

### 28.11 neutra_trascritta col `<think>` aperto (richiesta di Davide del 2026-12-14)

Registrata prima della misura. Domanda: C3 risolve i problemi quando il prompt apre il ragionamento invece di chiuderlo?
Nel job 32771 C3 risponde in 1-3 token anche con le premesse scritte; Violetto, col prefill vuoto, ragiona comunque per
esteso e chiude un secondo `</think>` (§28.8).

- **Condizione** `neutra_trascritta_think`, config `config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json`:
  - stessi 32 ingressi del job 32771 (bianca della neutra e testo integrale della trascritta), controllati ID per ID
    contro il suo `ingressi.jsonl`; il digest degli ingressi cambia solo per il nome della condizione;
  - stesso prompt del 32771 tranne il prefill: `<think>` al posto di `<think></think>` (contratto `f1-think-aperto`,
    formato di Violetto senza a capo), cioè un token in meno;
  - invariati: C3/32194 al passo 3.605, encoder SigLIP2 BF16, proiettori FP32, batch 1, greedy, system prompt, limite di
    3.072 token, arresto su EOS o al limite, correttori registrati.
- **Correttore:** valuta `<think>` + testo generato. Conta solo il testo dopo l'ultimo `</think>`; un ragionamento mai
  chiuso, anche se finisce con un numero, resta senza risposta finale (non interpretabile), come nel §7.4. Col prefill
  vuoto il ragionamento è già chiuso e si valuta il testo generato, come nei job 32731 e 32772.
- **Lettura secondaria**, separata dal punteggio: generazioni che chiudono il ragionamento, token prima della prima
  chiusura e dopo l'ultima, chiusure multiple; per i ragionamenti non chiusi, quante risposte sarebbero corrette leggendo
  il testo generato come risposta.
- **Confronti per ID:** contro `neutra_trascritta` del 32771 (stesso ingresso, prefill chiuso) e contro la trascritta di
  Violetto del 32730 (stesso testo, senza immagine, prefill chiuso). Coppie, arresti, token e tempi per condizione.
- **Verifiche prima della GPU** (job CPU):
  - il codice generalizzato riproduce il punteggio del 32772 (righe, TSV e tabelle identiche byte per byte);
  - il punteggio col `<think>` aperto dà gli esiti attesi su un'inferenza finta costruita dal 32771;
  - un'inferenza col `<think>` aperto attribuita alla config chiusa, o con prompt registrati col prefill vuoto, viene
    rifiutata;
  - prompt effettivi col processore di C3 uguali a quelli del 32771 senza `</think>` finale, e ai prompt della neutra e
    della trascritta del 32730 col testo integrale, l'immagine e il nuovo prefill.
- **Costo atteso:** al più 32 × 3.072 token, circa 51 minuti di generazione a 32 token/s.
- **Lettura prefissata:**
  - se C3 ragiona a lungo e risolve buona parte dei problemi, la risposta breve del 32771 dipende dal prefill chiuso;
  - se risponde ancora in pochi token, chiudendo subito il ragionamento o no, il percorso con l'immagine cambia il modo di
    rispondere qualunque sia il prefill;
  - esiti intermedi si riportano per compito, distinguendo le soluzioni interrotte al limite dalle risposte brevi. Il
    confronto con Violetto non è a parità di prefill: Violetto è misurato solo col prefill vuoto.

**Esito (job 32773-32775, commit `f41828f`).** Rapporto e predizioni per ID in
`rapporti/algebra-grafico-think-32773-32775/` sul Mac; output in `outputs/algebra-grafico/` sul cluster.

- **Verifiche** (32773, CPU, 1 min 31 s): 76 controlli conformi, compresa la riproduzione byte per byte del punteggio del
  32772. Ingressi uguali a quelli del 32771 in tutti i 32 ID. Prompt effettivi conformi 32 su 32: quelli del 32771 senza
  il `</think>` finale (381-525 token), uguali nel testo per i due ID archiviati del 32771 e per i quattro confronti
  col 32730.
- **Misura** (32774, H100 NVL; punteggio 32775). Corrispondenza senza problemi per la nuova inferenza, per il 32771 e
  per il 32730. Gli esiti ricalcolati sono uguali al 32772 in 128 righe su 128.
  - **C3 chiude il turno subito.** In 32 casi su 32 il primo token dopo `<think>` è `<|endoftext|>`: 0 token generati,
    nessun `</think>`, nessuna generazione al limite. Il correttore registrato dà 0/32, tutte senza risposta finale
    (ragionamento non chiuso). Anche la lettura secondaria non trova risposte: il testo generato è vuoto.
  - Contro neutra_trascritta: nessun problema risolto in più; si perde YMCVK, l'unico risolto nel 32771. Contro la
    trascritta: 32 problemi risolti solo da Violetto. Coppie entrambe giuste 0/8.
  - Costo: 0,07 s per domanda, 2,4 s in tutto; picco di memoria 6,06 GB.

  | compito | neutra_trascritta_think (C3) | neutra_trascritta (C3) | trascritta (Violetto) |
  |---|---|---|---|
  | somma | 0/16, 0 token | 1/16, 1-2 token | 16/16, 1.244 token in media |
  | prodotto | 0/16, 0 token | 0/16, 1-3 token | 16/16, 1.445 token in media, 1 al limite |
  | algebra | 0/32 | 1/32 | 32/32 |

- **Lettura.** Aprire il ragionamento non fa derivare C3: con la stessa immagine neutra e lo stesso testo, C3 passa da
  un numero di 1-3 token (prefill chiuso) alla fine immediata del turno (`<think>` aperto). La brevità del 32771 non
  dipende quindi dal prefill chiuso. Con entrambi i prefill il percorso con l'immagine sposta il decoder verso la fine
  del turno, mentre Violetto, sullo stesso testo e col prefill chiuso, ragiona per circa 1.344 token. Resta un limite
  già registrato: Violetto non è misurato col `<think>` aperto, quindi non si può escludere che il `<think>` aperto da
  solo porti il decoder a chiudere il turno. La conclusione principale non dipende da questa cella: col prefill
  chiuso, dove Violetto ragiona, C3 non deriva. L'addestramento dei proiettori su risposte brevi seguite da EOS resta
  un'ipotesi compatibile con l'esito.
- **Raccomandazione** per la discussione. Al checkpoint 3.605 i cambi di prompt non recuperano la derivazione: né il
  prefill chiuso né il `<think>` aperto la producono con l'immagine attiva. La scelta passa all'addestramento (obiettivi
  con ragionamento, mix, replay testuale), già riservata alla discussione. Un solo controllo d'inferenza resta utile
  prima di decidere, se si vuole il quadro 2×2 completo: Violetto sulla trascritta col `<think>` aperto, sugli stessi 32
  ID, al più circa 50 minuti di GPU. Se Violetto ragiona e risolve, la fine immediata del turno è propria del percorso
  visivo di C3. La scelta resta a Davide.

### 28.12 Violetto sulla trascritta col `<think>` aperto (richiesta di Davide del 2026-12-14)

Registrata prima della misura. Domanda: il `<think>` aperto da solo porta il decoder a chiudere il turno? È il controllo
indicato nel §28.11 e completa il quadro 2×2 prompt (chiuso o aperto) × percorso (Violetto senza immagine o C3 con la
neutra) sullo stesso testo. Tre celle sono già misurate: trascritta del 32730, neutra_trascritta del 32771,
neutra_trascritta_think del 32774. Manca Violetto col `<think>` aperto.

- **Condizione** `trascritta_think`, config `config/algebra_grafico/sviluppo-1-trascritta-think.json`:
  - Violetto congelato (lo snapshot del decoder di C3, senza encoder) sugli stessi 32 ID, col testo integrale della riga
    trascritta di `ingressi.jsonl` e senza immagine. Il testo è uguale ID per ID a quello della trascritta del 32730 e a
    quello delle misure del 32771 e del 32774, controllato contro i loro `ingressi.jsonl`;
  - stesso prompt della trascritta del 32730 tranne il prefill: `<think>` al posto di `<think></think>` (contratto
    `f1-think-aperto`), cioè un token in meno;
  - invariati: decoder BF16, batch 1, greedy, system prompt, limite di 3.072 token, arresto su EOS o al limite,
    correttori registrati.
- **Correttore e lettura secondaria:** come nel §28.11. Il correttore valuta `<think>` + testo generato e conta solo il
  testo dopo l'ultimo `</think>`; un ragionamento mai chiuso resta senza risposta finale. La lettura secondaria del
  ragionamento resta separata dal punteggio.
- **Confronti per ID:**
  - contro la trascritta del 32730 (stesso modello e stesso testo, prefill chiuso): effetto del solo prefill su Violetto;
  - contro neutra_trascritta_think del 32774 (stesso testo e stesso prefill, C3 con l'immagine neutra): effetto del
    percorso visivo col `<think>` aperto.
  - Il punteggio riporta anche il quadro 2×2, coppie, arresti, token e tempi per condizione.
- **Verifiche prima della GPU** (job CPU):
  - il codice generalizzato riproduce i punteggi del 32772 e del 32775 (righe, TSV e tabelle identiche byte per byte);
  - il punteggio dà gli esiti attesi su un'inferenza finta costruita dalla trascritta del 32730;
  - un'inferenza di Violetto attribuita alla config di neutra_trascritta_think, o con prompt registrati col prefill
    vuoto, viene rifiutata;
  - prompt effettivi col tokenizer di Violetto: nessun token d'immagine, testo integrale nel turno dell'utente, `<think>`
    in coda, un token in meno della trascritta del 32730; per i due ID di cui il 32730 ha archiviato il prompt della
    trascritta (somma e prodotto), testo uguale a quello col nuovo prefill.
- **Costo atteso:** col prefill chiuso Violetto genera in media circa 1.344 token. Se ragiona allo stesso modo, la misura
  richiede circa 22 minuti di generazione a 32 token/s, al più 51 minuti se tutte le risposte arrivano a 3.072 token.
- **Lettura prefissata:**
  - se Violetto ragiona e risolve buona parte dei problemi, la fine immediata del turno nel 32774 dipende dal percorso
    con l'immagine di C3, perché il `<think>` aperto da solo non la produce;
  - se anche Violetto chiude subito il turno o risponde in pochi token, il 32774 non separa il percorso visivo dal
    prefill: resta valida la sola conclusione col prefill chiuso (32771 contro 32730);
  - esiti intermedi si riportano per compito, distinguendo le soluzioni interrotte al limite, le risposte brevi e i
    ragionamenti non chiusi.

**Esito (job 32776-32778, commit `354ad34`).** Rapporto e predizioni per ID in
`rapporti/algebra-grafico-violetto-think-32776-32778/` sul Mac; output in `outputs/algebra-grafico/` sul cluster.

- **Verifiche** (32776, CPU, 1 min 23 s): 90 controlli conformi, comprese le riproduzioni byte per byte dei punteggi
  del 32772 e del 32775. Testi uguali a quelli del 32771 e del 32774 in tutti i 32 ID, nessuna immagine. Prompt
  effettivi conformi 32 su 32: 123 token, uno in meno della trascritta del 32730, uguali nel testo ai due prompt
  archiviati col nuovo prefill.
- **Misura** (32777, H100 NVL, 46 min; punteggio 32778). Corrispondenza senza problemi per la nuova inferenza e per
  quelle del 32730, del 32771 e del 32774. Gli esiti ricalcolati sono uguali a quelli del 32731 (96/96), del 32772
  (128/128) e del 32775 (160/160). Il punteggio rifatto sul Mac dalle predizioni copiate coincide byte per byte.
  - **Violetto ragiona a lungo e non chiude subito il turno.** In 32 casi su 32 genera fra 1.205 e 3.072 token, in
    media 2.792, contro 1.344 col prefill chiuso. Nessuna risposta sbagliata: 14/32 corrette (7/16 somme, 7/16
    prodotti), tutte con `</think>` fra il token 921 e il 2.741 seguito da una soluzione di 283-468 token. Le altre 18
    si fermano al limite di 3.072 token senza risposta finale.
  - Dei 18 troncati, 14 non chiudono il ragionamento e 4 lo chiudono tardi (token 2.750-3.035), poi vengono interrotti
    mentre scrivono la soluzione. La lettura secondaria registrata dà 11/14 sui non chiusi. A posteriori, col
    correttore registrato: in 16 dei 18 il ragionamento contiene già il valore giusto in un `\boxed`, e il modello
    continua a ricontrollare. Nessuno dei 32 testi contiene un `\boxed` sbagliato.
  - Contro la trascritta del 32730 (stesso modello e stesso testo): 14 problemi risolti in entrambe le condizioni, 18
    solo col prefill chiuso, nessuno solo col `<think>` aperto. Contro neutra_trascritta_think del 32774 (stesso testo
    e stesso prefill): 14 risolti solo da Violetto. Coppie entrambe giuste 0/8: in 6 coppie è risolta una sola
    variante, in 2 nessuna, sempre per troncamento.
  - Costo: 84,7 s per domanda e 2.709 s di generazione in tutto, il doppio dei 1.330 s col prefill chiuso, a 33
    token/s. Caricamento dei modelli 49,1 s, picco di memoria 6,06 GB.

  Quadro 2×2 sullo stesso testo (corretti/totale; token generati):

  | prompt | Violetto, senza immagine | C3, immagine neutra |
  |---|---|---|
  | chiuso, `<think></think>` | 32/32 (32730), 1.344 token in media | 1/32 (32771), 1-3 token |
  | aperto, `<think>` | 14/32 (32777), 1.205-3.072 token, 18 al limite | 0/32 (32774), 0 token |

- **Lettura.** Il `<think>` aperto da solo non porta il decoder a chiudere il turno. Sullo stesso testo e con lo stesso
  prefill Violetto ragiona in tutti i 32 casi, per almeno 1.205 token, mentre C3 con l'immagine neutra emette subito
  `<|endoftext|>`. La fine immediata del turno nel 32774 dipende quindi dal percorso di C3 con l'immagine. Lo stesso
  vale col prefill chiuso (1-3 token contro 1.344): con entrambi i prompt il percorso con l'immagine sopprime la
  derivazione. Il 14/32 di Violetto è limitato dal budget. I 3.072 token erano stati fissati con la prova tecnica col
  prefill chiuso; col `<think>` aperto il ragionamento si allunga di circa il doppio e prosegue dopo aver trovato la
  risposta. Il 14/32 misura quindi soprattutto il troncamento: le 16 risposte giuste nei testi troncati indicano che
  la soluzione c'è. La misura riguarda l'intero percorso con l'immagine neutra; l'attribuzione all'addestramento dei
  proiettori su risposte brevi seguite da EOS resta un'ipotesi compatibile con l'esito.
- **Raccomandazione** per la discussione. Il quadro 2×2 è completo e rafforza la conclusione dei §§28.10-28.11: al
  passo 3.605 è il percorso con l'immagine di C3, non il prompt, a impedire la derivazione. Altre varianti di prompt su
  questo checkpoint non sembrano utili, e un budget maggiore per Violetto col `<think>` aperto non cambierebbe la
  conclusione. La scelta passa all'addestramento (obiettivi con ragionamento, mix, replay testuale), riservato alla
  discussione con Davide.
