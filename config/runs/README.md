# Configurazioni dei run

## Ricette per l’ingresso comune

Il [formato](../../src/limite_vl/ricetta.py) `limite-vl-ricetta/1` identifica modello, adapter iniziale, corpus con SHA-256 del manifest, piano, addestramento, valutazioni e destinazione sotto `${OUTPUT_ROOT}/runs/`. Per le opzioni supportate cambia solo il JSON del nuovo run. Specifica una destinazione nuova e conserva le identità del corpus e dei pesi verificati.

| Ricette | Uso dei file registrati |
| --- | --- |
| [c3-mm1-riferimento-32194.json](c3-mm1-riferimento-32194.json) | Controllo di correttezza sul piano di C3/mm-1, adapter 32191 e coda storica esplicita. Il training principale resta da definire. |
| `c3-mm1-mista-collaudo.json`, `c3-mm1-mista-ripresa.json`, `c3-mm1-mista-b32a-collaudo.json` | Collaudi della [scheda §26](../../docs/SCHEDA_PILOTA_1.md). Dipendono dallo stato storico del passo 3.500, corrispondente al passo 1.750 con batch 32. |
| `c3-mm1-loss-a1.json`, `c3-mm1-loss-a2.json`, `c3-mm1-loss-b1.json`, `c3-mm1-loss-b2.json` | Confronto chiuso al passo 2.000. Nessuna prosecuzione o nuovo seme. |

Per un run autorizzato segui [inizializzazione, verifica, training e ripresa](../../README.md). Una ricetta con il solo seme dell’adapter serve a inizializzare. Per verifica e training usa quella definitiva con identità dei pesi.

- Il trainer traduce la ricetta in `limite-vl-f1/7`, con `addestramento.coda` esplicita. Registra `ricetta.json`, `config.json`, `piano.json` e `piano.tsv`. La ripresa verifica anche `consumati.tsv` fino al checkpoint.
- Per confrontare un piano con i consumi registrati usa `sbatch slurm/train_verifica_cpu.sbatch "$ricetta" "$consumati" coppie`. Il criterio `sequenza` confronta gli ID in ordine anche con altri confini dei lotti.
- L’opzione `--fino-al-passo N` di `slurm/train.sbatch` limita il tentativo a N aggiornamenti complessivi dall’inizio del piano. Il piano e lo scheduler restano interi.
- `piano.esempi_per_passo` fissa il batch effettivo. L’eventuale `addestramento.esempi_per_microbatch` deve essere un divisore più piccolo. L’accumulo pesa i token supervisionati. La loss è esplicita nella ricetta. Nelle config piatte l’assenza di `loss` indica `chunked_ce`.
- Nei collaudi misti `vision_precision` e `prodotti_proiettori` valgono `bf16` in training. In valutazione restano l’encoder BF16, i prodotti dei proiettori FP32 e batch 1. La cadenza facoltativa `addestramento.diagnostica_tensori_ogni_passi` vale 1 se omessa e 0 per disattivare la misura.

## Config piatte registrate

Le config `pilota1-*.json` e `f1-*.json` documentano gli ingressi dei trainer storici. Restano leggibili per provenienza, valutazione e confronti. Per il 32194 il job ha usato [f1-architetture-3-C.json](f1-architetture-3-C.json). Il launcher comune accetta le ricette della sezione precedente. Per risalire al codice di un job usa la revisione del [ledger](../../runs/ledger.tsv).

## Collaudi C7 dei lettori

I tre JSON documentano verifiche successive alla pubblicazione della pipeline. Conservano percorsi, split e SHA-256 completi dei manifest candidati in `data/manifests/`. I pesi delle sorgenti appartengono al collaudo. Un’ammissione vale per lo split e il compito specificati.

| Config | Manifest originali e prefissi delle impronte | Uso ancora supportato |
| --- | --- | --- |
| [UniMER e MAVIS](f0-c7-reader-unimer-mavis.json) | `unimer-candidato-2` (`97af10332`), `mavis-geometry-candidato-3` (`f3cca4736`) | Confronto dei record originali, ammessi e consegnati per formule, righe e geometria. |
| [PixMo-Cap](f0-c7-reader-pixmo.json) | `pixmo-cap-candidato-1` (`794787abf`) | Stesso confronto per didascalie e JPEG. La fedeltà della descrizione ai pixel resta da valutare. |
| [Sintetici v4](f0-c7-reader-synth.json) | `synth-v4-candidato-3` (`95a4ac348`) | Sorgenti train e dev per `stream.make_sources` col filtro per compito. Test e coppie restano riservati. |

Per le prime due config la CLI CPU [reader_smoke.py](../../scripts/reader_smoke.py) accetta `--config FILE --out DIR --summary FILE` con gli originali e il processor locale. Per i sintetici [manifest_check.py](../../scripts/manifest_check.py) verifica identità, discendenza e split con `--manifest DIR --out DIR`. Le vecchie invocazioni nelle note registrate documentano il protocollo di allora.
