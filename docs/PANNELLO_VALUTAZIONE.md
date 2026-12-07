# Pannello di valutazione e decontaminazione di Limite-VL (D6)

**Stato al 2026-11-02, perimetro della pipeline v1.5.**
- I download decisi dall'utente sono eseguiti e verificati (job 30463).
- Indice, gruppi e ruoli sono fissati in `pannello-v3` (job 30469), prima di qualsiasi valutazione del modello. v3
  corregge sei problemi di `pannello-v2` (§8) con gli stessi criteri e lo stesso seme.
- Nessun modello è stato valutato su questi ruoli. L'assegnazione resta da approvare nei dettagli (D6, §7).
- Il 2026-11-02:
  - il confronto fra versioni usa `metrica_primaria` (§8). `pannello-v3` non cambia;
  - i sintetici v4 sono la prima sorgente di training confrontata con `pannello-v3` (job 30518, §6.2, S2 §2.9).
- Il 2026-11-06 UniMER e MAVIS sono confrontati con `pannello-v3` (job 30651-30652, §6.2, S2 §§3-4). Il pannello non
  cambia.

Collegamenti: piano F0 (`docs/F0_IMPLEMENTATION_PLAN.md`, decisione D6, punti 3 e 7), campione candidato
(`docs/F0_CAMPIONE_CANDIDATO.md`), pipeline §§5.5, 5.8, 6.1, 15, S1 §§3-4.

**Evidenze di questo documento:**
- inventario dei benchmark locali: job 30457-30458 (`outputs/panel_inventory/run1`) e job 30464 (`run2`, con i
  benchmark nuovi);
- download: `data/logs/fetch-20261030-153329-p10-pannello.log` e verifica degli hash del job 30463
  (`outputs/verify/report-30463.tsv`);
- indice e gruppi: job 30469, in `data/decontam/pannello-v3` (indice e `verifica.json`) e `data/panel/pannello-v3`
  (`summary.json` con conteggi, copertura, sha256 dei file, riesame dei legami testuali e confronto con v2), codice
  `c9765ca` (`scripts/panel_index.py`, `scripts/panel_groups.py`, `slurm/panel_groups.sbatch`);
- collaudi delle correzioni: suite CPU del job 30468 (`tests/test_panel.py`, 53 controlli); confronto fra versioni
  corretto e collaudato nei job 30517 e 30523 (`tests/test_panel.py`, 64 controlli);
- decontaminazione dei sintetici v4 contro `pannello-v3`: job 30517-30518 (`data/decontam/pannello-v3/synth-v4`) e
  revisione dei candidati nel job 30522 (`outputs/decontam_review/campione-1`), S2 §§2.9-2.10;
- decontaminazione di UniMER e MAVIS contro `pannello-v3`: prove limitate nei job 30646, 30647 e 30649, scansioni
  complete nei job 30651-30652 (`data/decontam/pannello-v3/unimer`, `data/decontam/pannello-v3/mavis-geometry`), S2
  §§3-4;
- storiche: sovrapposizioni per pHash fra i benchmark già indicizzati (job 30459, `outputs/panel_overlaps/run1`),
  stati dei sintetici v4 già presenti in v3 (job 30460);
- fonti primarie: API e schede di Hugging Face, articoli e repository ufficiali, consultati il 2026-10-30.

`pannello-v1` (job 30465) e `pannello-v2` (job 30466) sono superati e mai usati per valutazioni; i loro file restano
dove sono. v1 non raggruppava le pagine dello stesso documento UCSF di DocVQA; per v2 vedi §8.

Nel documento:
- **scaricato** vuol dire che i file del manifest del download sono presenti, con hash verificato;
- **indicizzato** vuol dire presente in `data/decontam/pannello-v3`;
- **usato** o **consultato** vuol dire che è servito a una scelta;
- **legame confermato** vuol dire pixel identici dopo la normalizzazione, provenienza o stesso problema dichiarati nei
  dati, oppure lo stesso testo nella forma conservativa per i benchmark di solo testo;
- **candidato** vuol dire somiglianza: pHash vicino o uguale, testo uguale dopo `normalize_words`, stesso nome di file.
  Un pHash uguale indica un candidato duplicato e non dimostra che le immagini siano identiche;
- **evidenza diretta** (irrisolto) è un candidato fra un elemento di sviluppo e uno di test, registrato sull'elemento
  di test;
- **gruppo inammissibile** è un gruppo confermato con un'evidenza diretta su un suo membro di test, oppure con
  copertura incompleta del confronto: tutti i suoi membri di test restano nel test ma escono dalla metrica primaria;
- **test utilizzabile** è il test senza gruppi inammissibili, la base della metrica primaria.

## 1. Inventario verificato

Per tutte le sorgenti qui sotto i file del manifest sono presenti e gli hash sono verificati, e nessuna immagine è
illeggibile (job 30464, 30469).

| Benchmark (repo@revisione) | Contenuto | Elementi e immagini indicizzati | Usi precedenti |
| --- | --- | --- | --- |
| MathVista `AI4Math/MathVista@2b6ad694` | testmini 1.000 con risposta (936 in inglese, 62 in cinese, 2 in persiano); test 5.141 con la risposta vuota; `metadata` con 31 sorgenti d'origine, contesto e compito | 6.141 | solo le dimensioni delle immagini (job 29649) |
| MathVerse `AI4Math/MathVerse@3bc86196` | 788 problemi in 5 versioni con immagine (3.940) e 788 Text Only | 4.728 (3.940 immagini) | 29649 |
| MathVision `MathLLMs/MathVision@2837ddb3` | test 3.040 con risposta; testmini 304, contenuto per intero nel test | 3.344 | 29649 |
| We-Math `We-Math/We-Math@527c44d4` | testmini 1.740 domande su 525 problemi (`ID`) | 1.740 | 29649 |
| DynaMath_Sample `DynaMath/DynaMath_Sample@bc7fcd1a` | 10 varianti già generate per 501 problemi | 5.010 | 29649 |
| Geoperception `euclid-multimodal/Geoperception@c34c5956` | 11.657 domande, 7 predicati, figure di Geometry3K | 11.657 | struttura letta (job 30026) |
| VisOnlyQA Real `ryokamoi/VisOnlyQA_Eval_Real_v1.1@3747d137` | 900 domande: grafici, chimica, geometria | 900 | 30026 |
| VisOnlyQA Synthetic `ryokamoi/VisOnlyQA_Eval_Synthetic@ef0b5fbc` | 700 domande: 3D, geometria sintetica | 700 | 30026 |
| OlympiadBench `Hothan/OlympiadBench@91184b52` | 18 sottoinsiemi; in inglese `OE_MM_maths_en_COMP` 150, `OE_MM_physics_en_COMP` 456 (271 problemi su 606 con 2-9 immagini), `OE_TO_maths_en_COMP` 674 solo testo | 8.476 elementi, 5.875 immagini | `OE_TO_maths_en_COMP` nella suite testuale |
| UniMER-Test (`wanderkid/UniMER_Dataset@2343ddd9`, `UniMER-Test.zip`) | spe 6.762, cpe 5.921, sce 4.742, hwe 6.332 (manoscritto) | 23.757 | i primi 200 di spe e di cpe (job 29448-29761) |
| OCRBench v1 `echo840/OCRBench@92a54bd1` | 1.000 domande, 10 tipi e 25 dataset d'origine: VQA su scene 200, su documenti 200, estrazione di campi 200, formule manoscritte (HME100K) 100, 6 tipi di riconoscimento da 50 | 1.000 | nessuno |
| DocVQA val `lmms-lab-encoder/DocVQA@539088ef` | 5.349 domande su 1.286 pagine (`docId`) di 938 documenti UCSF; `question_types` | 5.349 | nessuno |
| ChartQA `ahmed-masry/ChartQA@af8b6f5c` | val 1.920 su 1.056 grafici, test 2.500 su 1.509; metà `human` e metà `augmented` | 4.420 | nessuno |
| MUIRBench `MUIRBENCH/MUIRBENCH@4c393cff` | 2.600 domande su 2-9 immagini (11.264), 12 compiti, 10 relazioni; 1.300 coppie rispondibile/non rispondibile (`counterpart_idx`; la risposta della variante è "None of the choices provided") | 2.600 elementi, 11.264 immagini | nessuno |
| MV-MATH `PeijieWang/MV-MATH@b22144b7` | 2.009 problemi di matematica in inglese con 2-8 immagini; 11 materie; risposta a scelta 1.109, a un passo 800, a più passi 100 | 2.009 elementi, 6.061 immagini | nessuno |
| MMStar `Lin-Chen/MMStar@bc98d668` | 1.500 domande a scelta, 6 capacità da 250; origine in `meta_info`: SEEDBench 424, MMBench 366, MathVista 345, AI2D 196, MMMU 100, ScienceQA 69 | 1.500 | nessuno |
| Suite testuale (job 29348) | AIME 2024 30, AIME 2025 30, AIME 2026 30, HMMT feb 2025 30, HMMT feb 2026 33, BeyondAIME 100, APEX shortlist 47, MATH-500 500 | 800 | AIME 2026 usata per scegliere (job 29685-29697); AIME 2025 e HMMT 2026 nella baseline (job 29393) |
| GSM8K `openai/gsm8k@740312ad` | test 1.319 | 1.319 | nessuno |
| IFEval `google/IFEval@966cd895` | 541 istruzioni verificabili a regole | 541 | nessuno |

**Sintetici v4.** Test (300) e coppie (300) del manifest v4 hanno le chiavi di v3, e test e coppie v3 sono stati
consultati nelle valutazioni F1c (job 29741-29761). Con la stessa chiave lo stato è identico per 277 scene di test su
300 e per 217 coppie su 300 (job 30460). Restano nello split `test` del manifest, quindi fuori dal training, ma sono
sviluppo e diagnostica, non test finale.

**Sovrapposizioni fra benchmark** (job 30469, `elementi_legati_fra_insiemi` di `summary.json`; uguali a v2 salvo il
testo di APEX):
- **MathVista.** Testmini e test non condividono ID. Le 382 coppie con lo stesso pHash del job 30459 erano candidati
  duplicati, non una prova. Con i legami confermati, 266 elementi del test stanno nel gruppo di un elemento del
  testmini.
- **MathVision.** Il testmini è un sottoinsieme del test: 304 ID su 304, con gli stessi pixel.
- **Geometry3K e affini.** Pixel identici collegano Geoperception a MathVista e MathVerse: 3.450 elementi di
  Geoperception stanno in un gruppo con il test di MathVista, 1.669 con MathVerse, 756 con il testmini di MathVista.
  Le geometrie di VisOnlyQA Real non hanno pixel identici altrove: per loro restano solo candidati.
- **Grafici e documenti dentro MathVista.** 111 elementi del test di ChartQA e 113 di DocVQA val stanno nel gruppo di
  un elemento del testmini di MathVista; 609 di ChartQA test e 250 di DocVQA val in quello di un elemento del test di
  MathVista.
- **MMStar.** I 345 elementi che vengono da MathVista sono tutti legati per nome del file d'immagine.
- **Testo.** Il commento della suite in `limite_evals/suites.py` dichiara 4 problemi di APEX già in AIME 2025 e
  HMMT feb 2025.
  - 2, con HMMT feb 2025, hanno lo stesso testo anche nella forma conservativa: sono legami confermati.
  - 1, con AIME 2025, coincide solo dopo `normalize_words`: il LaTeX è scritto diversamente (`$AB=14,BC=7,…$` contro
    `$AB=14$, $BC=7$, …`). È un candidato, quindi il problema resta nel test ma fuori dal test utilizzabile.
  - Il quarto non è stato individuato.

**File fuori da Git che riguardano il pannello.** Snapshot in `hf/hub/datasets--*`, link in `data/eval-datasets`,
indici e liste in `data/decontam/{p6,f1eval,text,pannello-v1,pannello-v2,pannello-v3}`, gruppi in
`data/panel/{pannello-v1,pannello-v2,pannello-v3}`, esiti storici in `outputs/eval`, `outputs/eval_f1_formulas`,
`outputs/f1c`. Sono in `docs/ARTIFACT_INVENTORY.tsv`.

## 2. Copertura per capacità

| Capacità (v1.5) | Sviluppo | Test finale riservato | Lacuna |
| --- | --- | --- | --- |
| Matematica, STEM, geometria | MathVista testmini in inglese, MathVerse, We-Math, MathVision testmini, Geoperception | MathVision test, DynaMath_Sample, OlympiadBench multimodale in inglese, VisOnlyQA, MV-MATH | nessuna |
| Formule stampate | UniMER-Test, parte di sviluppo | UniMER-Test spe, cpe e sce, resto | nessuna. hwe (manoscritto) è solo diagnostica |
| OCR | metà dei gruppi di OCRBench | l'altra metà | nessuna |
| Documenti a pagina singola | metà dei documenti di DocVQA val | l'altra metà | nessuna |
| Grafici | ChartQA val | ChartQA test | nessuna |
| Tabelle | domande `table/list` di DocVQA, MathVista `table` (TabMWP) | domande `table/list` di DocVQA | ChartQA non misura le tabelle (§2.1) |
| Poche immagini (matematica e confronto) | metà dei gruppi di MUIRBench | l'altra metà; MV-MATH; OlympiadBench con più immagini | nessuna |
| Visione generale di supporto | metà dei gruppi di MMStar; MUIRBench | l'altra metà di MMStar | nessuna |
| Domande senza risposta | varianti di MUIRBench | varianti di MUIRBench | nessuna con un'immagine sola (§2.1) |
| Mantenimento del testo | AIME 2024-2026, HMMT feb 2025 e 2026, GSM8K, IFEval | MATH-500, BeyondAIME, APEX, OlympiadBench `OE_TO_maths_en_COMP` | i controlli di IFEval non sono nel valutatore (§4) |

**Fuori dal perimetro della prima versione** (pipeline v1.5): documenti a più pagine (MMLongBench-Doc e MP-DocVQA non
scaricati, righe commentate in `downloads/sources.tsv`), manoscritto come capacità (MathWriting rimandato; hwe e le
componenti manoscritte di OCRBench e DocVQA restano, ma non sono criteri di avanzamento) e video. Non sono stati scelti
CharXiv, InfographicVQA e OCRBench v2, perché la capacità è già coperta o il costo non torna.

### 2.1 Dove si misurano domande senza risposta, tabelle e visione generale

Domande per ruolo; fra parentesi il test utilizzabile (`pannello-v3`).

| Proprietà | Dove (sviluppo / test, domande) | Limiti |
| --- | --- | --- |
| Domande senza risposta | MUIRBench: 567 / 733 (662) varianti non rispondibili, ciascuna nello stesso gruppo della sua rispondibile | solo con più immagini. Con un'immagine sola il pannello non ha domande senza risposta: lacuna dichiarata. VizWiz (foto con "unanswerable") resta un candidato futuro, non scaricato |
| Tabelle | DocVQA `table/list`: 934 / 846 (814); MathVista testmini con contesto `table`: 70 in sviluppo (62 da TabMWP); estrazione di campi da moduli e scontrini in OCRBench: 122 / 78 | ChartQA ha solo grafici. Il test delle tabelle è DocVQA: tabelle dentro pagine di documenti, senza tabelle di calcolo pure. `question_types` è una lista: una domanda può contare in più tipi |
| Visione generale | MMStar: 855 / 645 (518), con le 6 capacità in entrambi i ruoli; MUIRBench su foto, mappe, scene, immagini mediche; OCRBench, VQA su scene: 96 / 104 | MMStar è sbilanciato dai legami con MathVista (§3.2) |

## 3. Ruoli (D6)

### 3.1 Regole

- **Sviluppo:** tutto ciò che serve a scegliere encoder, proiettore, risoluzione, mix, durate e soglie. Si consulta
  più volte, e i suoi risultati non sono una prova finale.
- **Test finale riservato:** non si consulta prima della valutazione finale. Si usa una volta, con un protocollo fissato
  prima, e dopo non si prendono decisioni.
- **Diagnostica:** analisi mirate (versioni, varianti, immagine tolta, tipi di domanda, non rispondibili). Non è una
  conferma indipendente; sui dati del test si fa solo dopo la valutazione finale.
- **Solo decontaminazione:** elementi senza risposta, fuori lingua o non verificabili (MathVista test e non inglese,
  sottoinsiemi di OlympiadBench in cinese o con dimostrazioni). Servono a escludere dati dal training.
- **Gruppi:** elementi collegati da un legame confermato formano un gruppo, anche fra benchmark diversi. Un gruppo
  con un membro di sviluppo, o già consultato, va tutto nello sviluppo; altrimenti, con un membro di test, tutto nel
  test. Nessun gruppo sta in due ruoli. Per i benchmark di solo testo il legame testuale richiede lo stesso testo
  nella forma conservativa (`decontam.exact_text`: NFC e spazi compressi). Operatori, segni, numeri, disuguaglianze e
  condizioni restano intatti; l'uguaglianza dopo `normalize_words` è solo un candidato (`testo_permissivo`).
- **Ruoli e split:** ogni benchmark ha l'elenco dei suoi split autorizzati (`EXPECTED_SPLITS`). Uno split diverso,
  per esempio un train di ChartQA entrato nell'indice, ferma il run invece di diventare test.
- **Estrazione:** per OCRBench, DocVQA, MUIRBench e MMStar ogni gruppo va in sviluppo se il suo rango (`split_rank`
  col seme 0 sull'ID del gruppo) è sotto 0,5; per UniMER-Test sotto 0,05. L'ID del gruppo dipende solo dai membri,
  quindi lo stesso gruppo ha la stessa estrazione in ogni run con lo stesso seme.
- **Già consultato:** un dato già consultato non diventa test cambiando etichetta. Oggi lo sono:
  - AIME 2026, AIME 2025 e HMMT 2026;
  - i primi 200 di spe e i primi 200 di cpe di UniMER-Test;
  - test e coppie dei sintetici v3, e quindi gli stati condivisi da v4.
- **Irrisolti:** un candidato fra un elemento di test e uno di sviluppo è un'evidenza diretta sull'elemento di test.
  - L'inammissibilità alla metrica primaria vale per tutti i membri di test del suo gruppo confermato, perché
    documenti, varianti e coppie di MUIRBench restano indivisibili.
  - Il gruppo resta nel test: un candidato non fonde gruppi e non sposta nulla nello sviluppo.
  - La verifica visiva conferma il legame, e allora il gruppo esce dal test, oppure lo esclude, e allora il gruppo
    torna utilizzabile.

  Contano come evidenze dirette:
  - pHash entro 4 bit;
  - lo stesso nome di file di ChartQA in split diversi;
  - testi uguali di almeno 15 parole fra benchmark diversi;
  - testi di solo testo uguali solo dopo `normalize_words`.

  Un candidato è **forte** se pHash e testo collegano gli stessi due gruppi. Nessuna fusione passa per una catena di
  candidati.
- **Completezza del confronto pHash:**
  - per ogni immagine i vicini dello stesso gruppo si tolgono prima di qualsiasi limite;
  - le coppie si raccolgono da entrambe le direzioni;
  - il limite operativo (`--max-compare` 50.000) conta i gruppi vicini. Se un'immagine lo supera, il suo gruppo ha
    copertura incompleta ed è inammissibile come un gruppo irrisolto. In v3 nessuna immagine lo supera;
  - il limite dei dettagli salvati per la revisione (`--max-saved` 50 per elemento) non cambia il confronto.
- **Convenzione delle immagini:** pHash e sha256 dei pixel dopo `processing.to_rgb_v1` (la `to_rgb` fino al commit
  `0512c18`, congelata), con le trasparenze su bianco (`rgb-su-bianco/1`), dichiarata nell'indice. Scansione e
  revisione usano quella dell'indice (§5). La `to_rgb` corrente (`rgb-su-bianco/2`) non entra negli indici.
- **Protezione dal training:** ogni elemento del pannello, in qualunque ruolo, sviluppo compreso, resta fuori dal
  training. Un record di training legato a uno di essi è escluso; con un candidato irrisolto va in quarantena (S1 §3).
- **Esposizione pregressa:** la decontaminazione del nuovo training non toglie quello che SigLIP2 e Violetto possono
  aver visto prima.
- **Versioni:** una modifica produce una versione nuova (`pannello-v4`), mai una correzione dei file esistenti. Dopo
  la prima valutazione del modello sul test l'assegnazione non cambia più.

### 3.2 Assegnazione (`pannello-v3`, seme 0)

Domande per ruolo; fra parentesi i gruppi. Il test utilizzabile esclude i gruppi inammissibili ed è la base della
metrica primaria del test.

| Capacità | Sviluppo | Test finale riservato | Test utilizzabile | Diagnostica o solo decontaminazione |
| --- | --- | --- | --- | --- |
| Matematica e geometria | MathVista testmini in inglese 936 (907); MathVerse 4.728 (757); We-Math 1.740 (518); MathVision testmini 304 più i 306 del test con le stesse immagini (304); DynaMath 10 (1 problema, legato a MathVista) | MathVision test 2.734 (2.724); DynaMath 5.000 (495 problemi); OlympiadBench 606 multimodali, di cui 271 con più immagini (in tutto 1.280 col solo testo); MV-MATH 2.009 (2.008) | MathVision 2.731; DynaMath 4.960; OlympiadBench 1.280; MV-MATH 2.003 | MathVista test e non inglese 5.205; OlympiadBench, altri sottoinsiemi 7.196 |
| Percezione | Geoperception 11.657 (902); VisOnlyQA Real 4 (grafici legati al testmini di MathVista) | VisOnlyQA Real 896 (546), Synthetic 700 (609) | Real 631; Synthetic 700 | — |
| Formule | UniMER-Test 1.261 (spe 542, cpe 476, sce 243: i 400 consultati, il 5% estratto e i loro gruppi) | UniMER-Test 16.164 (spe 6.220, cpe 5.445, sce 4.499) | 16.164 | hwe 6.332, diagnostica |
| OCR | OCRBench 525 (485) | OCRBench 475 (445) | 447 | componenti manoscritte (150), riportate a parte |
| Documenti a pagina singola | DocVQA 2.681 domande, 644 pagine, 468 documenti UCSF | DocVQA 2.668 domande, 642 pagine, 470 documenti | 2.569 domande, 620 pagine, 450 documenti | `question_types` |
| Grafici | ChartQA val 1.920 più 113 del test, legati al testmini di MathVista (111) o nello stesso gruppo di elementi di val (2); 1.105 gruppi | ChartQA test 2.387 (1.458) | 1.730 | `human` e `augmented` |
| Poche immagini | MUIRBench 1.134 (462; 567 coppie) | MUIRBench 1.466 (458; 733 coppie) | 1.324 (662 coppie intere) | non rispondibili; `Ordered_Pages` e `Video` fuori perimetro |
| Visione generale | MMStar 855 (809) | MMStar 645 (617) | 518 | MMStar per capacità |
| Testo | AIME 2024, 2025, 2026 (90); HMMT feb 2025 e 2026 (63); GSM8K 1.319; IFEval 541; APEX 2 (testo identico a HMMT feb 2025) | MATH-500 500; BeyondAIME 100; APEX 45; OlympiadBench `OE_TO_maths_en_COMP` 674 (compreso sopra) | MATH-500 500, BeyondAIME 100, APEX 44 (un problema candidato verso AIME 2025; il quarto in comune non individuato, §1) | — |
| Sintetici | dev del manifest v4 (2.870); test (300) e coppie (600) v4 | nessuno per ora (§3.5) | — | coppie controfattuali v4 |

Evidenze dirette nel test: 1.300, di cui 191 forti, in 743 gruppi inammissibili. Nessun gruppo ha copertura
incompleta.

| Benchmark | Evidenze dirette (forti) | Altri membri esclusi col gruppo | Controparti principali in sviluppo |
| --- | --- | --- | --- |
| ChartQA | 626 (90) | 31 (altre domande sullo stesso grafico) | ChartQA val 529; OCRBench in sviluppo 254; il testmini di MathVista 94 |
| VisOnlyQA Real | 263 (7) | 2 | MathVista testmini, MathVerse, Geoperception, MMStar (geometrie); ChartQA val (grafici) |
| MUIRBench | 131 (41) | 11 (controparti e domande con immagini comuni) | MUIRBench in sviluppo 101; MMStar 30 |
| MMStar | 125 | 2 | MathVista testmini 95; MUIRBench 25 |
| DocVQA | 85 (44) | 14 (altre pagine o domande dello stesso documento) | OCRBench in sviluppo 81 (la componente `docVQA`) |
| DynaMath | 32 | 8 (altre varianti dello stesso problema) | MathVision, MathVerse, MMStar e MUIRBench in sviluppo |
| OCRBench, MV-MATH, MathVision, APEX | 28 (9), 6, 3, 1 | 0 | vari; APEX verso AIME 2025 (`testo_permissivo`) |

Un elemento può avere controparti in più insiemi. Molti candidati sono grafici o pagine di documento con la stessa
impaginazione, che il pHash a 64 bit non distingue: solo la verifica visiva dice quali sono duplicati. Le esclusioni
per gruppo non sono contaminazioni confermate: seguono la regola dell'indivisibilità.

Note:
- MathVista test e i sottoinsiemi non inglesi servono solo alla decontaminazione.
- Il manifest v4 non cambia: test e coppie restano nello split `test`, fuori dal training, e il pannello li usa per
  sviluppo e diagnostica.
- `data/panel/pannello-v3/elements.jsonl.gz` è il manifest del pannello. Ha un elemento per riga con:
  - gruppo, ruolo fisso e finale, motivo;
  - evidenze dirette, gruppo irrisolto, copertura incompleta;
  - ammissione alla metrica primaria (`metrica_primaria`).

  `groups_excluded.jsonl.gz` elenca i gruppi inammissibili con i motivi. Mancano le metriche per benchmark (D4) e le
  varianti del contratto (C3).
- Gli sbilanciamenti vengono dai gruppi indivisibili. Si possono correggere solo con una regola nuova, decisa prima di
  qualsiasi valutazione (§7):
  - **MUIRBench:** due gruppi di 232 e 210 domande, legati da immagini riusate, finiscono interi da una parte. Così il
    test ha tutte le 234 domande su immagini mediche e 268 delle 348 `Ordered_Pages`.
  - **MMStar:** il ragionamento logico ha 192 domande in sviluppo e 58 nel test, perché le domande da MathVista vanno
    nello sviluppo.

### 3.3 DocVQA val per documento

- **Unità:** il documento UCSF (`ucsf_document_id`). Tutte le domande sulle pagine dello stesso documento stanno nello
  stesso gruppo, insieme agli elementi con pixel identici di altri benchmark. In `pannello-v1` il gruppo era la
  pagina (`docId`), e 347 unioni mancavano.
- **Legami con altri benchmark:**
  - 31 gruppi con MathVista e 2 con MathVista e MMStar;
  - i documenti con un elemento nel testmini di MathVista vanno nello sviluppo.
- **Candidati con OCRBench.** La componente `docVQA` di OCRBench (50 domande) non ha pixel identici in DocVQA val.
  Nel test di DocVQA ci sono 85 domande con evidenza diretta, 44 forti; 81 hanno un candidato nella metà di sviluppo
  di OCRBench. Il loro documento intero è inammissibile, con altre 14 domande senza evidenza propria. Se la verifica
  conferma un legame, il documento esce dal test; se lo esclude, torna utilizzabile.
- **Esito:** sviluppo 2.681 domande, 644 pagine, 468 documenti; test 2.668, 642, 470, di cui utilizzabili 2.569
  domande, 620 pagine, 450 documenti. Nessun documento sta in due ruoli (`docvqa_documenti_in_piu_ruoli` = 0).
- **Training futuro:** il train di DocVQA (non scaricato) va confrontato con val per documento UCSF, oltre che per pixel.

### 3.4 MUIRBench: varianti e coppie

- Tutti i 2.600 `counterpart_idx` corrispondono a un elemento, e formano 1.300 coppie rispondibile/non rispondibile.
- Ogni coppia sta in un solo gruppo: 1.262 coppie avevano già immagini identiche, per le altre 38 il legame viene dal
  riferimento.
- I gruppi seguono anche le immagini condivise fra domande diverse. Per questo sono 920, e due superano le 200
  domande.
- **Test utilizzabile:** 662 coppie intere (1.324 domande); 71 coppie sono inammissibili per intero; 567 coppie stanno
  nello sviluppo. Nessuna coppia è divisa fra ammessa ed esclusa: il controllo `verifica_coppie` di `summary.json`
  ferma il run se ne trova una.
- **Fuori perimetro:**
  - relazione `Ordered_Pages` (presentazioni, ragionamento fra pagine): 80 in sviluppo, 268 nel test;
  - tipo `Video` (fotogrammi): 52 e 44.

  Si riportano a parte e non sono criteri di avanzamento (D4).

### 3.5 Componente nuova riservata: regole, non costruita

Non si costruiscono ora generatori nuovi né il test sintetico finale. La pipeline chiede di conservare una componente
riservata con verità indipendente dove possibile. Generarla alla fine non basta a garantire contenuti mai visti:
- il generatore è lo stesso codice che produce il training. Una chiave nuova può dare uno stato già presente: le scene
  `function` hanno 7.074 stati per 15.000 scene, e 2.792 scene di train hanno lo stato di un record di test o delle
  coppie (S2 §2.6);
- il renderer è lo stesso. Un contenuto nuovo non è una distribuzione visiva nuova;
- l'esposizione pregressa di SigLIP2 e Violetto a figure simili non si esclude.

Regole per quando si costruirà, con l'ok dell'utente:
1. **La novità si misura.** Lo stato di ogni scena (`stato_scena_sha256`: la specifica senza chiave, versione e stile)
   si confronta con tutti gli stati di tutti i manifest: v3 e v4, train, dev, test e coppie, esclusi e quarantena
   compresi. È contenuto nuovo solo uno stato assente.
2. **Componenti delle combinazioni.** In un esempio con più immagini ogni componente si controlla da solo. L'esempio
   è contenuto nuovo solo se lo sono tutti i suoi componenti. Se i componenti sono già usati e nuova è solo la
   combinazione, è una **nuova combinazione di contenuti già usati**: misura la composizione, non la lettura di
   contenuti mai visti, e si riporta a parte.
3. **Domande.** Una domanda nuova su uno stato già usato è una combinazione (stato, domanda) nuova, non un contenuto
   nuovo.
4. **Spazi di stati piccoli.** Le famiglie con pochi stati, come `function` a un solo grafico, non bastano senza
   cambiare il generatore. Si dichiara, senza forzare.
5. **Tempi.** Chiavi, semi e numerosità si fissano nel manifest del pannello prima di qualsiasi addestramento. Si
   genera solo per la valutazione finale, e il risultato si consulta una volta.

Test e coppie v4 già consultati restano sviluppo o diagnostica, protetti dal training.

## 4. Download eseguiti

Gruppo `p10-pannello` di `downloads/sources.tsv`, autorizzato dall'utente il 2026-10-30. Il manifest è
`downloads/manifests/p10-pannello.tsv`, generato con `build_manifests.sh`. Il trasferimento è passato da
`fetch_manifest.sh`, con i limiti del kit: 30 file, 1.680 MiB, nessuno già presente, nessun errore. Gli hash sono
verificati dal job 30463, 30 file su 30.

| Benchmark | Repository | Revisione | File | Byte |
| --- | --- | --- | --- | --- |
| OCRBench v1 | `echo840/OCRBench` | `92a54bd1384387c178d5a07140a2d85e0a3d12e1` | `data/test-00000-of-00001.parquet` | 67.576.988 |
| DocVQA val | `lmms-lab-encoder/DocVQA` | `539088ef8a8ada01ac8e2e6d4e372586748a265e` | `DocVQA/validation-0000[0-5]-of-00006.parquet` | 1.055.835.028 |
| ChartQA | `ahmed-masry/ChartQA` | `af8b6f5c08c95085271561c2a3f9d15f2b5a9031` | `data/val-00000-of-00001.parquet`, `data/test-00000-of-00001.parquet` | 50.238.778 + 68.916.402 |
| MUIRBench | `MUIRBENCH/MUIRBENCH` | `4c393cffc985c77d28de3b9045e2e5186920df80` | `data/test-0000[0-4]-of-00005.parquet` | 429.440.985 |
| MV-MATH | `PeijieWang/MV-MATH` | `b22144b7d9315ce30c7ee8ce1bbaaa7b52fa8674` | `MV-MATH.json`, `images.zip` | 3.977.469 + 43.215.035 |
| MMStar | `Lin-Chen/MMStar` | `bc98d668301da7b14f648724866e57302778ab27` | `mmstar.parquet` | 41.798.712 |
| GSM8K | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `main/test-00000-of-00001.parquet` | 419.088 |
| IFEval | `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `ifeval_input_data.jsonl` | 207.111 |

Si aggiungono i `README.md` e i `.gitattributes`, di pochi KB.

Nessuno di questi repository era già nella cache, quindi nessun file è stato scaricato due volte. Il gruppo `p9-pannello`
(MMLongBench-Doc e MP-DocVQA) non è stato scaricato.

**Licenze dichiarate:**
- ChartQA GPL-3.0, MUIRBench CC-BY-4.0, MV-MATH MIT, GSM8K MIT, IFEval Apache-2.0;
- la copia di DocVQA porta `apache-2.0`, ma i documenti vengono dalla UCSF Industry Documents Library;
- OCRBench e MMStar non dichiarano una licenza nella scheda.

Il progetto è solo di ricerca: le fonti si citano e i dati non si ridistribuiscono.

**Codice da aggiungere prima di usarli:**
- IFEval: i controlli delle istruzioni del repository ufficiale (google-research `instruction_following_eval`) non sono
  nel valutatore vendorizzato. Vanno clonati in `third_party/` a un commit fissato, oppure riscritti.
- GSM8K: è nella suite del valutatore senza revisione; va fissata e collegata in `data/eval-datasets`.
- Valutatore del modello VL per capacità, con le metriche ufficiali dei benchmark: punto 7 del piano F0.

## 5. Indice e gruppi: stato e copertura

**Indice** `data/decontam/pannello-v3/index.json` (job 30469, sha256 `02fb3cbf…`, schema `panel-index/2`). Ha una
voce per immagine e una per ogni elemento di solo testo: 99.713 voci, cioè 92.658 immagini e 7.055 testi.
- Ogni voce ha pHash, sha256 dei pixel, dimensioni, testo e i campi per gruppi e copertura.
- La convenzione delle immagini è dichiarata nell'indice: `rgb-su-bianco/1`, cioè `processing.to_rgb` di allora (oggi
  `processing.to_rgb_v1`, congelata) con le trasparenze su bianco. È la stessa di v1 e v2, che però non la
  dichiaravano: i valori di pHash e pixel non cambiano.
- Gli elementi con più immagini (MUIRBench, MV-MATH, OlympiadBench) hanno una voce per immagine, con la posizione.
- ChartQA è letto da due file esatti, val e test. Un train scaricato in futuro nella stessa cache non entra.
- Copre tutti i 26 repository riservati del catalogo. Nessuna immagine è illeggibile, e nessun percorso di MV-MATH manca.
- **Verifica** (`panel_index.py --verify`, `verifica.json`): rileggendo le sorgenti con gli stessi lettori dell'indice,
  92.658 voci su 92.658 ritrovano il proprio elemento, la propria posizione e lo stesso sha256 dei pixel. Nessun errore.
- Gli indici `p6` e `f1eval` non hanno lo sha256 dei pixel e usano la convenzione storica `grigio-diretto/0`
  (`convert("L")`, che ignora l'alfa). Restano come evidenze storiche delle scansioni fatte, senza essere riscritti.

**Compatibilità verificata.** Nel job 30468, su dati costruiti nei test:
- `decontam.py scan` legge l'indice del pannello, usa la sua convenzione e ritrova a distanza 0 la copia di un PNG
  trasparente. Con le due convenzioni lo stesso PNG dista 44 bit. Un indice senza convenzione dichiarata è rifiutato,
  salvo `--convention`;
- `decontam_review.py` ritrova le immagini delle voci del pannello per elemento e posizione, e si ferma se una voce
  non corrisponde;
- la stessa risoluzione (`panel_index.resolve_entries`) è quella verificata sull'indice reale.

**Sui dati reali** (job 30517-30518, S2 §2.9): `decontam.py scan --kind synth` ha confrontato i 60.900 record dei
sintetici v4 con tutte le voci di `pannello-v3`, con identità dei pixel, pHash e domande. La verifica di compatibilità
ha superato 23 controlli su 23:
- convenzione, schema e sha256 dell'indice;
- `verifica.json`;
- perimetro con tutti i ruoli;
- identificativi ricondotti al record e all'elemento.

La revisione dei 264 candidati con `decontam_review.py` (job 30522) ha ritrovato le immagini dal nuovo indice senza
errori.

**Gruppi** `data/panel/pannello-v3`: 85.991 elementi in 51.386 gruppi.

| File | Contenuto | sha256 |
| --- | --- | --- |
| `elements.jsonl.gz` | elemento, gruppo, ruolo, motivo, evidenze dirette, gruppo irrisolto, copertura, `metrica_primaria` | `dacbea54…` |
| `links.jsonl.gz` | legami confermati che hanno unito due gruppi | `1f61f676…` |
| `candidates.jsonl.gz` | 49.141 candidati salvati su 61.038, con tipo e distanza (al più 50 per elemento) | `7874b3b2…` |
| `unresolved.jsonl.gz` | evidenze dirette per elemento di test, con controparti (al più 10) e forza | `e107baef…` |
| `groups_excluded.jsonl.gz` | 743 gruppi inammissibili, con motivi e membri | `b1d623f4…` |
| `summary.json` | conteggi, copertura per ruolo (anche `test_ammesso`), regole, seme, riesame e confronto con v2 | — |

Unioni per tipo di legame:

| Legame | Unioni nuove | Conferme di gruppi già uniti |
| --- | --- | --- |
| pixel identici | 26.587 | 4.607 |
| MathVerse `problem_index` | 1.990 | 1.950 |
| We-Math `ID` | 492 | 723 |
| DynaMath, varianti | 3.872 | 637 |
| MathVision testmini-test | 0 | 304 |
| DocVQA `docId` | 0 | 4.063 |
| DocVQA documento UCSF | 347 | 4.064 |
| ChartQA `imgname` | 0 | 1.855 |
| UniMER-Test, stessa formula | 931 | 4 |
| solo testo, stesso testo nella forma conservativa | 3 (in v2, con `normalize_words`, 26) | 0 |
| MUIRBench, controparti | 38 | 2.562 |
| MMStar → MathVista | 345 | 0 |

**Copertura del confronto pHash.**
- Sono confrontate 68.901 immagini (tutte tranne UniMER-Test), con 35.886 coppie candidate fra gruppi diversi.
- Nessuna immagine ha superato il limite operativo: nessun gruppo ha copertura incompleta.
- Il massimo di vicini di altri gruppi per immagine è 220 in ChartQA e OCRBench, 219 in MathVista e VisOnlyQA Real,
  197 in MMStar.
- 113 elementi hanno più di 200 vicini di altri gruppi. In v2 il taglio a 200 vicini colpiva 124 immagini, e veniva
  applicato prima di togliere quelli dello stesso gruppo.

**Limiti.**
- **UniMER-Test.** Le formule sono quasi bianche, e i loro vicini pHash non hanno senso (job 30039). Per loro contano
  solo pixel e formula identici: è una regola, non un troncamento.
- **Domande di rito.** I testi in più di 25 gruppi non contano come candidati: 16 testi in Geoperception, 6 in
  MathVista, 1 in OCRBench.
- **Testi di solo testo.** La forma conservativa non riconosce lo stesso problema scritto con un LaTeX diverso: quei
  casi restano candidati (§8).
- **Sorgenti di training.** Sono confrontati con questo indice i sintetici v4, UniMER, MAVIS e PixMo-Cap (§6.2); le altre
  sorgenti locali no.

## 6. Piano minimo di decontaminazione

### 6.1 Per benchmark

| Benchmark | Materiale | Strumenti | Adattamenti indispensabili | Copertura |
| --- | --- | --- | --- | --- |
| Tutti i benchmark visivi del pannello | `pannello-v3` | `decontam.py scan` con la convenzione dell'indice, `decontam_review.py` (correlazione dei pixel a 64×64, immagini esatte dal nuovo indice) | portare lo sha256 dei pixel nella scansione delle sorgenti di training | pixel, pHash, testo, provenienza dichiarata |
| UniMER-Test | immagini e formule | `scripts/unimer_test_overlap.py` (run2); `scripts/panel_decontam.py` con `latex.despace` e `visible_tokens` | formule normalizzate di UniMER-Test e delle risposte HME100K di OCRBench, confrontate con UniMER-1M il 2026-11-06 (§6.2); restano le altre sorgenti con formule (MMFineReason) | formule, pixel |
| Suite testuale, GSM8K, IFEval | testi | `replay_decontam.py` (copertura degli n-gram) | estendere il confronto a MMFineReason e alle domande delle altre sorgenti; individuare il quarto problema in comune di APEX | testo |

**Somiglianze non confermate.** pHash e n-gram danno solo candidati (S1 §4).
- **Conferma:** pixel identici dopo la normalizzazione, provenienza dichiarata, oppure lo stesso problema verificato dal
  codice. `decontam_review.py`, con la somiglianza dei pixel ≥ 0.90 e il rapporto d'aspetto entro 1.2, decide quali
  candidati guardare.
- **Candidato irrisolto fra training e pannello:** resta in quarantena, fuori dal training.
- **Candidato irrisolto fra sviluppo e test:** rende inammissibile il gruppo finché non si risolve (§3.1).

### 6.2 Subito per v4 e dopo con le altre sorgenti

- **Eseguito per v4 il 2026-11-02** (job 30517-30518, S2 §2.9). Pixel, pHash e domande (`texts_of` per il tipo
  `synth`) su 60.900 record, contro tutte le voci di `pannello-v3`:
  - nessuna immagine con pixel identici;
  - nessun candidato testuale;
  - 264 record con candidati pHash, soprattutto verso DynaMath (178), i cui grafici di funzioni hanno la stessa
    impaginazione.

  La somiglianza dei pixel non supera mai 0,80 (job 30522). I candidati vanno in quarantena per gruppo, nel manifest
  `data/manifests/synth-v4-candidato-2`, finché la verifica visiva non li risolve. v4 non ha legami di provenienza: è
  generata.
- **UniMER e MAVIS, metodo** (2026-11-06, `scripts/panel_decontam.py`, S2 §§3-4). Ogni record contro tutte le voci
  dell'indice, in ogni ruolo, come per v4. Adattamenti specifici:
  - **immagini originali.** Gli shard hanno immagini ridimensionate (UniMER fino a 4x, MAVIS a 2304 patch): i loro
    pixel non possono coincidere con quelli di un originale. L'identità dei pixel si controlla quindi sull'immagine
    originale dello zip dello snapshot, lo stesso tipo di immagine che il pannello indicizza, e anche sul PNG dello
    shard e, per le righe ritagliate di UniMER, sui ritagli costruiti come li costruisce il loader;
  - **UniMER, formule.** La formula visibile di run2 (`latex.effective_label`, `visible_tokens`) contro UniMER-Test
    (le formule del pannello) e contro le risposte delle 100 domande HME100K di OCRBench, lette dal parquet della
    revisione del pannello. Oltre 20 token visibili è un candidato; le formule più brevi restano evidenze senza
    effetto, come in run2. Il pHash delle formule non si usa (§5, Limiti). Le righe ritagliate confrontano le righe del
    LaTeX, che sono i loro target;
  - **MAVIS, testi.** 10-gram di `normalize_words` (max_df 25 dell'indice) per caption, diagram_generation, le tre
    domande e il CoT di `text_en`, e per la descrizione canonica e le domande del loader. text_zh, text.jpg e
    vision_dominant.jpg non sono negli shard e non si confrontano;
  - **regole testuali esplicite** (`panel-decontam/2`, correzione del 2026-11-06). La frequenza di un 10-gram nella
    sorgente non decide nulla: serve solo a raggruppare e ordinare i casi da esaminare. Una corrispondenza testuale è
    senza effetto solo se tutti i suoi 10-gram sono coperti da una regola esplicita del suo campo, verificata sul testo
    del record; un altro 10-gram, o un'altra corrispondenza dello stesso record, lo lascia candidato. La regola è una
    sola, `enumerazione_punti_loader` (`TEXT_RULES` in `panel_decontam.py`, versione 1, sha256 registrato nei manifest):
    - vale solo nel campo `descrizione_del_loader`;
    - copre un 10-gram che, in ogni sua occorrenza, è una sequenza di dieci etichette consecutive della riga `Points:`
      della descrizione canonica (`f1_schema.render_geometry`: una lettera maiuscola per punto, in ordine alfabetico);
    - la descrizione si ricalcola dal JSON del record e deve avere lo sha256 `descrizione_sha256` del manifest;
    - la stessa sequenza in una didascalia, in una domanda o nel CoT resta un candidato.

    La riga è scritta dal loader e contiene solo le lettere dei punti, nulla del problema: in comune con le dodici
    lettere A-L di un problema di AIME 2025 I non indica contaminazione.

    La regola precedente (`panel-decontam/1`, job 30647-30652) ignorava in ogni campo i 10-gram presenti in più di 25
    record di MAVIS. È abolita: un problema specifico ripetuto in molte varianti perdeva così tutti i candidati
    testuali. Il caso è quello delle 50 domande verso MathVision 753. Anche la deduplicazione dei testi dell'indice
    (`TextIndex`, max_df 25) è un'altra cosa: riguarda le formule di rito del pannello.
- **UniMER e MAVIS, esiti** (job 30651-30652, versioni nuove `unimer-candidato-2` e `mavis-geometry-candidato-2`).
  Tutti i record sono scansionati, con shard e zip verificati per sha256, e nessun controllo manca.

  | Sorgente | Confermate | Candidati | Evidenze senza effetto | Cambi di stato |
  | --- | --- | --- | --- | --- |
  | UniMER, 1.016.135 record | 2 record (1 gruppo): l'immagine di UniMER-Test già esclusa da run2 | 404 formule lunghe di UniMER-Test, le quarantene di run2 | 152.413 record con formule brevi di UniMER-Test, 4 con formule brevi di OCRBench | nessuno |
  | MAVIS, 199.050 record, `mavis-geometry-candidato-3` (job 30676) | nessuna, nemmeno verso MathVerse | 714 record in 156 gruppi: pHash verso MathVision 587, MV-MATH 119, We-Math 12, MathVerse 8, MathVista 1; testo verso MathVision 753 50 (domande di MAVIS) e verso UniMER-Test 5 (cifre ripetute) | 20.066 record con sole enumerazioni dei punti coperte dalla regola | 2.284 record in quarantena: 693 da candidato-2, 1.591 dal riesame |

  `mavis-geometry-candidato-2` (job 30652) aveva deciso con la regola di frequenza abolita: 664 candidati, i 50 record
  verso MathVision 753 ignorati, 693 record in quarantena. `candidato-3` ne riesamina le decisioni testuali sulla
  stessa scansione, senza riammissioni (S2 §3).

  Le versioni nuove ereditano split e gruppi; la verifica ricalcola le transizioni dalla scansione. Nessun candidato è
  risolto: la verifica a vista dei gruppi in quarantena deciderà, in una versione nuova, quali riammettere. Il pannello
  non cambia, perché i record di training non sono suoi elementi.

  La decontaminazione dice solo se un record coincide con un elemento del pannello o gli somiglia, nei controlli
  dichiarati. Non dice se la risposta del record è corretta (golden answer: checker, revisione e stima di S4) e non è una
  certificazione statistica (C8 non è applicato). Un record "nessuna corrispondenza" non è certificato pulito.
- **PixMo-Cap, metodo ed esiti** (2026-11-11, `scripts/pixmo_inventory.py`, job 30812-30813;
  `docs/F0_CAMPIONE_CANDIDATO.md` §7). Ogni riga dei 25 parquet locali è confrontata con tutte le voci dell'indice, in
  ogni ruolo, con gli helper e le regole di UniMER e MAVIS:
  - pixel normalizzati dell'originale del parquet e del JPEG dello shard, che è una copia ridimensionata e ricodificata
    (la trasformazione dello sharding è rifatta: stessi byte in 235.896 record su 235.896);
  - pHash entro 4 bit delle due immagini;
  - 10-gram della didascalia del loader (max_df 25 dal lato dell'indice), senza regole che li coprano: la frequenza in
    PixMo non decide nulla. Le sei richieste fisse del loader si confrontano una volta.

  | Righe | Confermate | Candidati | Non verificabili | Nessuna corrispondenza |
  | --- | --- | --- | --- | --- |
  | 235.897 | 0 | 248 (226 pHash, 22 testo) | 1 (immagine illeggibile, fuori dagli shard) | 235.648 |

  - I candidati pHash vanno soprattutto verso MathVision (93 righe) e DynaMath (85), poi MMStar 23, MathVista 21, ChartQA
    20, OCRBench 16 e VisOnlyQA Real 13.
  - I candidati testuali sono sequenze di cifre o di lettere e frasi generiche, verso AIME, OlympiadBench, MATH-500,
    MathVision e UniMER-Test.
  - Proposta: quarantena fino alla verifica, non applicata. Scansione `data/decontam/pannello-v3/pixmo-cap`, con tutte
    le corrispondenze.
- **Ancora da confrontare:**
  - MMFineReason contro tutto il pannello. Fra le sue sorgenti dichiarate (`data/lang/mmfinereason/stats.json`) ci sono
    `FineVision-geometry3k`, che tocca le figure di Geometry3K in MathVista, MathVerse e Geoperception, e WeMath2, degli
    autori di We-Math. Ci sono anche AI2D e ScienceQA, da cui vengono 196 e 69 domande di MMStar. MMR1 (1,27 milioni di
    righe) è un aggregato con una composizione interna non inventariata;
  - LLaVA contro MMStar (immagini di SEEDBench e MMBench) e MUIRBench, e contro il resto del pannello (confronto
    preliminare in `docs/F0_CAMPIONE_CANDIDATO.md` §7.8).
- **Con le aggiunte proposte** (`docs/F0_CAMPIONE_CANDIDATO.md`, non scaricate):
  - il train di ChartQA contro val, test, MathVista e le componenti ChartQA di OCRBench;
  - il train di DocVQA contro val per documento UCSF, contro MathVista e contro la componente `docVQA` di OCRBench;
  - TabMWP contro MathVista, che lo usa come sorgente;
  - M4-Instruct contro MUIRBench;
  - il replay testuale contro GSM8K e IFEval.

## 7. Decisioni dell'utente

1. Approvare ruoli e assegnazione di `pannello-v3` (D6), oppure indicare le modifiche. Per esempio una quota diversa
   da 0,5, o un'estrazione stratificata per compito in MUIRBench e per capacità in MMStar. Una regola nuova produce
   `pannello-v4` e va decisa prima di qualsiasi valutazione.
2. Irrisolti: approvare la regola di §3.1 e la verifica visiva, senza agenti. La regola vale per gruppo: i gruppi
   inammissibili restano nel test, fuori dalla metrica primaria, finché la verifica non li risolve. La verifica si fa
   per gruppo, a partire dai 191 candidati forti; i gruppi inammissibili sono 743.

   I 743 gruppi possono restare esclusi (chiarimento dell'utente del 2026-11-04). Risolverli tutti non è un
   prerequisito per avanzare: la metrica primaria usa solo il test utilizzabile (`metrica_primaria`). La verifica serve
   solo a recuperare elementi di test, e si fa quando un gruppo blocca un compito preciso.
3. Metriche (D4):
   - MUIRBench con e senza `Ordered_Pages` e `Video`;
   - OCRBench con e senza le componenti manoscritte;
   - le metriche ufficiali: accuratezza rilassata di ChartQA, ANLS di DocVQA.
4. Domande senza risposta con un'immagine sola: accettare la lacuna, oppure aggiungere un candidato (VizWiz) con un
   download separato.
5. Componente nuova riservata: costruirla più avanti, con le regole di §3.5.
6. Controlli di IFEval in `third_party/` (clone a un commit fissato) prima di usare IFEval.

## 8. Correzioni di pannello-v3 e confronto con v2

Sei problemi circoscritti di `pannello-v2`, corretti nel codice `c9765ca`, collaudati dal job 30468
(`tests/test_panel.py`, 53 controlli; suite di 25 file e 990 controlli, nessun fallimento) e applicati nel job 30469.
Seme, quote, regole dei ruoli e schema degli ID di gruppo non cambiano: un gruppo con gli stessi membri ha lo stesso ID
e la stessa estrazione.

| # | Problema in v2 | Correzione | Collaudo |
| --- | --- | --- | --- |
| 1 | L'irrisolto marcava solo l'elemento di test coinvolto | evidenza diretta sull'elemento, inammissibilità per tutti i membri di test del gruppo; nessuna fusione, nessuno spostamento; controllo delle coppie di MUIRBench | pagina di un documento e membro di una coppia |
| 2 | Il legame di solo testo usava `normalize_words`, che toglie operatori e segni | legame solo con `exact_text` (NFC, spazi compressi); il resto è candidato `testo_permissivo`; riesame delle 26 unioni di v2 | problemi diversi per operatore, disuguaglianza, segno negativo, `x²` |
| 3 | Il taglio a 200 vicini rendeva le liste asimmetriche, `j <= i` perdeva coppie e i vicini dello stesso gruppo consumavano il limite | vicini dello stesso gruppo tolti prima; coppie non ordinate da entrambe le direzioni; limite operativo che conta i gruppi; copertura incompleta esplicita; limite dei dettagli separato | vicinato asimmetrico, copie dello stesso gruppo, limite superato |
| 4 | `decontam.py` e la revisione calcolavano il pHash senza comporre le trasparenze, l'indice dopo `to_rgb` | funzioni condivise in `limite_vl.decontam`; convenzione dichiarata negli indici e nelle scansioni; un indice senza dichiarazione richiede `--convention`; storici non riscritti | copia di un PNG trasparente ritrovata a distanza 0 |
| 5 | La revisione si aspettava nomi di file, ID originali e un'immagine per riga | lettori condivisi con l'indice; ogni voce ritrova elemento, posizione e pixel, altrimenti errore | MUIRBench, MV-MATH con zip, UniMER; posizioni scambiate e voci assenti |
| 6 | Il glob `data/*.parquet` di ChartQA avrebbe preso un train futuro; uno split inatteso diventava test | file esatti val e test; split attesi per benchmark, il resto ferma il run | train presente nella cache, split inatteso |

**Confronto con v2** (`confronto_precedente` e `riesame_testo_precedente` di `summary.json`):
- **Elementi:** gli stessi 85.991.
- **Ruoli:** cambia un solo elemento. Il problema di APEX che coincide con AIME 2025 solo in forma permissiva torna
  dallo sviluppo al test, inammissibile. Non c'è nessuna estrazione nuova.
- **Gruppi:** da 51.363 a 51.386 (+23). Delle 26 unioni testuali di v2 ne restano confermate 3, tutte con testo
  identico: 2 APEX-HMMT feb 2025 e 1 coppia di OlympiadBench. Le altre 23 sono candidati:
  - 22 sono coppie di OlympiadBench, tutte `solo_decontaminazione`: 21 in cinese e 1 di dimostrazioni in inglese
    (`TP_TO_maths_en_COMP`). Differiscono per scrittura del LaTeX, due punti a larghezza piena o parti
    dell'enunciato;
  - 1 è APEX-AIME 2025.

  Non si presume che siano tutte problemi diversi: aspettano la verifica.
- **Candidati:**
  - coppie pHash da 34.646 a 35.886 (+1.240), trovate dal confronto completo, soprattutto fra grafici (ChartQA,
    VisOnlyQA, MathVista, OCRBench);
  - più 23 `testo_permissivo`.

  Le evidenze dirette passano da 1.299 a 1.300 (+1, APEX): le coppie in più collegano elementi già irrisolti, oppure
  ruoli diversi da sviluppo-test.

| Benchmark | Test utilizzabile v2 | Test utilizzabile v3 | Differenza | Motivo |
| --- | --- | --- | --- | --- |
| ChartQA | 1.761 | 1.730 | −31 | altre domande sugli stessi grafici dei 626 con evidenza |
| DocVQA | 2.583 | 2.569 | −14 | altre domande degli stessi documenti |
| MUIRBench | 1.335 | 1.324 | −11 | controparti e domande con immagini comuni |
| DynaMath | 4.968 | 4.960 | −8 | altre varianti degli stessi problemi |
| MMStar | 520 | 518 | −2 | stesso gruppo |
| VisOnlyQA Real | 633 | 631 | −2 | stesso gruppo |
| APEX | 44 | 44 | 0 | il test sale a 45, con un problema inammissibile |
| MathVision, MV-MATH, OCRBench, OlympiadBench, UniMER-Test, VisOnlyQA Synthetic, MATH-500, BeyondAIME | invariato | invariato | 0 | — |

Le riduzioni vengono dalla regola d'indivisibilità, non da contaminazioni confermate: nessun candidato è stato
verificato a vista.

**Limiti e lavoro residuo:**
- verifica visiva dei 743 gruppi inammissibili, a partire dai 191 candidati forti, senza agenti; l'esito va in
  `pannello-v4`. È facoltativa: i gruppi possono restare esclusi dalla metrica primaria, e risolverli tutti non è un
  prerequisito per avanzare (§7, punto 2);
- le 23 unioni testuali ora candidate e il quarto problema in comune di APEX: confronto a vista o con una regola
  testuale più fine, da decidere;
- delle sorgenti di training sono confrontati con `pannello-v3` i sintetici v4, UniMER e MAVIS (§6.2). Le scansioni
  storiche e gli indici `p6` e `f1eval` restano nella convenzione `grigio-diretto/0`, e non si mescolano con quella
  nuova;
- il pannello copre solo i benchmark scaricati. I due gruppi molto grandi di MUIRBench restano indivisibili (§3.2).

**Confronto fra versioni** (correzione del 2026-11-02, codice `fe85a97`). `compare_panels` dava il test utilizzabile
del pannello precedente con la regola di v2, "test senza `irrisolto_con`". Nel formato v3 un membro di test può essere
escluso per il gruppo, perché irrisolto o con copertura incompleta, senza un proprio `irrisolto_con`. Confrontando due
v3 la regola avrebbe contato uscite false.
- Ora decide `metrica_primaria` quando il campo c'è, anche False; la regola di v2 vale solo per i formati precedenti,
  senza il campo.
- Il confronto v2 → v3 di `summary.json` non era toccato, perché il precedente era v2. `pannello-v3` non è rigenerato.
- Collaudi in `tests/test_panel.py` (job 30517), su due v3 identici e su un precedente nel formato v2. I due v3 hanno
  membri esclusi per gruppo o per copertura incompleta, e danno zero entrate e zero uscite; la regola vecchia ne
  avrebbe contate 2. Il formato v2 resta compatibile.

**Candidati dai sintetici verso il test** (S2 §§2.9-2.10), per `pannello-v4`. Sette record di sviluppo sintetico (dev
3, test 1, coppie 3) hanno candidati pHash verso sette elementi di test:
- DynaMath: cinque varianti dei problemi 44, 96 e 329;
- UniMER-Test `sce-0000116`;
- MathVision test 1274.

Con la regola di §3.1 sarebbero evidenze dirette e renderebbero inammissibili i gruppi di quegli elementi. L'indice di `pannello-v3`
non contiene i sintetici, quindi v3 non le registra. La somiglianza dei pixel di tutti i candidati è sotto 0,80.

**Esito della revisione umana** (S2 §2.13, job 30915; nessun ruolo di `pannello-v3` cambia):
- **Sei legami giudicati a contenuto diverso**, quindi non sono evidenze dirette:
  - `synth-0026407` e `synth-test-00007` verso DynaMath 329;
  - `synth-pair-00050-b` verso DynaMath 96;
  - `synth-0017751` verso DynaMath 44;
  - `synth-0011211` e `synth-pair-00115-b` verso MathVision 1274 e UniMER-Test `sce-0000116`.
- **Uno incerto.** `synth-pair-00074-b` verso DynaMath 96 variante 8 è la stessa retta y = x + 1, con domanda e
  risposta diverse. Il riesame tecnico conclude contenuto diverso (`docs/revisioni/synth-v4-campione-2-riesame-incerti.md`).
  `synth-v4-candidato-3` lo accetta (S2 §2.14): integrazione-3 (job 30917) ne ha verificato gli ingressi contro le
  identità registrate. Il legame quindi non è più materiale per `pannello-v4`, e nessun ruolo di `pannello-v3` cambia.
