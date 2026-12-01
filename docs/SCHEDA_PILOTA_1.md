# Scheda del primo pilota: tre encoder preaddestrati su coordinate e intersezioni visibili

**Stato:** aggiornata il 2026-12-01. I tre addestramenti comparativi sono conclusi (job 31912-31914), con la prima
tabella sullo sviluppo (job 31915, §10) secondo il protocollo registrato prima dei run (§8, commit `bef56cb`). Davide
ha scelto SigLIP2 SO400M NaFlex come encoder di Limite-VL. L'esperimento di sola inferenza sulle coordinate (§10.3),
registrato prima dell'inferenza, è concluso (job 31928-31931): aiuta solo l'anello attorno al punto nominato, di poco.
Il primo run F1 del proiettore (§11) è concluso (job 31949, punteggio 31950): sullo sviluppo v4 impara conteggi,
forme, grafici e numeri scritti, ma non lega le lettere alle posizioni, e sullo sviluppo del pilota resta sotto il 31912
(§11.8). Il
riservato resta chiuso. Storia: ingressi dei tre encoder (job 31876), passo tecnico (31878), insiemi e correttore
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
