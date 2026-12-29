# Prova tecnica R2 da e0abdbb

Prima della GPU si fissa una sola derivata, locale alla tabella di SigLIP2 durante forward, backward e accumulo con determinismo stretto. Nessuna selezione SDPA manuale. I due prodotti Hᵀ g W sono in FP32 pieno su coefficienti arrotondati una volta da FP64. La coda rimane nel grafo nativo di indicizzazione.

Per ogni forma del piano dal 5 al 24 (46, 120 immagini), si usa la base canonica CPU FP64 di 256 impulsi con bilineare antialias, senza allineamento degli angoli. Si rifiuta una differenza J₀ − J con norma assoluta massima per riga sopra 1e−12. Con u = 2⁻²⁴, k = 2(h+w)+4, γ = ku/(1−ku) si richiede per elemento prima del cast

    |dx − Jᵀg| ≤ γ |J₀|ᵀ |g| + |J₀ − J|ᵀ |g| + 1e−12 max_canale |g|.

Il massimo è sulle posizioni dello stesso canale. Si rifiutano subnormali FP32 in ingresso, valori non finiti, zeri strutturali violati e cast diversi. Le cancellazioni con |Jᵀg| sotto l'1% della somma assoluta sono censite separatamente. La soglia è assoluta anche in quei casi.

Su CUDA si confrontano i byte del forward nativo anche con coda, tre grafi nuovi e tre derivate sul quarto grafo con dY fisso. Si ripete su 32×34 e 10×18 con dY reale di ogni via. Per i soli tempi locali si disattiva il determinismo per entrambi, con un riscaldamento e quattro coppie alternate sincronizzate. Il totale previsto è 276 + 36 + 20 = 332 derivate isolate. Per ciascuna vecchia R2 si misura un lotto strumentato e due senza osservatori, per le sole R1 Diretto e C3 un lotto stretto al 5. Totale 44 backward di microbatch senza aggiornamenti. L'identità delle repliche comprende ogni gradiente pre-clipping e il contributo non nullo della tabella.

Un errore comune impedisce tutte le copie. Occorrono evidenze intatte e concordi per ciascuna via ammessa. Al 9 il riferimento nasce in continuità con l'8, in un processo diverso dalla ripresa. Ogni discordanza interrompe la via prima della pubblicazione. Al 24 la rilettura avviene in un terzo processo. I limiti cumulativi sono 72 aggiornamenti, 48 backward esterni, 384 derivate isolate, 256 token imposti, 116 GiB, 105 minuti GPU e 60 minuti CPU. Escluse le continuazioni scientifiche.
