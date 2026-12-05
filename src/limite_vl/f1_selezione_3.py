"""Norm dei rami DeepStack dopo il 2×2 (docs/SCHEDA_PILOTA_1.md §23; incarico di Davide del 2026-12-05): varianti,
riferimenti storici, confronti e regola registrati prima dei run della serie f1-architetture-3.

**Varianti** (blocchi indicizzati da zero):
- C3: principale 24, rami 8 e 16 reiniettati dopo i blocchi 0 e 1 del decoder con h + rms(h).detach() · r, norm dei
  rami dopo il 2×2 (norma_rami "post-shuffle": LayerNorm affine sui 4.608 canali del blocco, γ e β di 4.608 elementi
  per ramo); F3: principale 26, rami 8, 16 e 24 dopo i blocchi 0, 1 e 2, stessa somma e stessa norm dei rami.
- C2 e F2: le C ed F storiche del §22 (job 32166 e 32169, serie f1-architetture-2), con la LayerNorm per patch prima
  del 2×2 nei rami (1.152 elementi di γ e β per ramo, "pre-shuffle").
Il principale ha in tutte la LayerNorm affine per patch prima del 2×2. Le config nuove sono quelle storiche salvo
`formato`, `norma_rami` e `inizializzazione` (CAMPI_DIVERSI); i pesi iniziali sono quelli del job 32112 coi tensori
compatibili copiati e γ = 1, β = 0 nuovi per la norm dei rami.

**Confronti** al passo 3.605 (CONFRONTI): C3 − C2, F3 − F2, F3 − C3; F2 − C2 è descrittivo e deve riprodurre il §22.10.
Punteggi, componenti, struttura e bootstrap sono quelli del §22 (limite_vl.f1_selezione): stessi ID, correttori,
parametri di generazione, 10.000 repliche con numpy.random.default_rng(20261206), grappoli estratti per componente in
ordine di nome. Gli indici dipendono solo dai componenti, non dalle varianti: le repliche di C2 e F2 sono quelle del job
32171 (bootstrap_componenti lo replica e restituisce anche i tassi dei singoli componenti, per pagine e coordinate).

**Regola** (§22.4 fra le due finaliste nuove, `scelta_finaliste`): riferimento = primario maggiore fra C3 e F3;
ammessa l'altra se il suo primario è al più 3 punti sotto e ogni famiglia al più 5 punti sotto (estremi inclusi); fra le
ammesse la TTFT minore; a parità entro la variabilità (|ΔTTFT| ≤ massimo fra le due ampiezze) meno parametri visivi
attivi, poi primario maggiore. Latenza col metodo del §22.5 sui due checkpoint finali nuovi, nello stesso job e sulla
stessa H100; i checkpoint finali storici C2 e F2 si misurano nella stessa rotazione solo come riferimento descrittivo.

Solo libreria standard, più numpy nel bootstrap.
"""
from __future__ import annotations

from fractions import Fraction

from . import f1_selezione as S

SERIE = "f1-architetture-3"
SERIE_STORICA = "f1-architetture-2"
NUOVE = ("C3", "F3")
STORICHE = ("C2", "F2")
VARIANTI = NUOVE + STORICHE
LETTERA = {"C3": "C", "F3": "F", "C2": "C", "F2": "F"}
STORICA_DI = {"C3": "C2", "F3": "F2"}
NORMA_RAMI = "post-shuffle"
NORMA_RAMI_STORICA = "pre-shuffle"
CONFIG = {"C3": f"config/runs/{SERIE}-C.json", "F3": f"config/runs/{SERIE}-F.json",
          "C2": S.CONFIG["C"], "F2": S.CONFIG["F"]}
# sha256 delle config nuove (scripts/f1_architetture_3.py configura) e dei pesi iniziali nuovi (preparazione 32191,
# outputs/f1-architetture-3/iniziale/<X>/vl_adapter.safetensors): registrati prima della verifica, del collaudo e dei run
# (scheda §23.2).
CONFIG_SHA256 = {"C3": "77482bbc3bd54a3dfa961e48b543f41b65ef74449051298a8522e2cfe9e7f5b2",
                 "F3": "fe46699c22989458590e47bf76532ff38fdc2e8187a4dc508f21897526a4aa8a",
                 "C2": S.CONFIG_SHA256["C"], "F2": S.CONFIG_SHA256["F"]}
INIZIALE_SHA256 = {"C3": "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e",
                   "F3": "a9fd68c6331e446d5c3a4003ca075c7eb7a481a6af8d422ce1bff195f02579aa",
                   "C2": S.INIZIALE_SHA256["C"], "F2": S.INIZIALE_SHA256["F"]}
ARCHITETTURA = {  # blocco principale, rami (blocco, inserimento), somma della reiniezione, ordine della norm dei rami
    "C3": (24, ((8, 0), (16, 1)), "rms", NORMA_RAMI), "F3": (26, ((8, 0), (16, 1), (24, 2)), "rms", NORMA_RAMI),
    "C2": (24, ((8, 0), (16, 1)), "rms", NORMA_RAMI_STORICA),
    "F2": (26, ((8, 0), (16, 1), (24, 2)), "rms", NORMA_RAMI_STORICA)}
CAMPI_DIVERSI = ("formato", "inizializzazione", "norma_rami")  # config nuova contro la storica della stessa variante
ELEMENTI_NORM_RAMI = {"post-shuffle": 4608, "pre-shuffle": 1152}  # γ e β per ramo
PASSO_FINALE, PASSI_DESCRITTIVI, ESPOSIZIONI = S.PASSO_FINALE, S.PASSI_DESCRITTIVI, S.ESPOSIZIONI

# ---------------------------------------------------------------- riferimenti storici (job 32162-32171, commit 5e977c3)
RUN_STORICI = {"C2": "outputs/f1-architetture-2/run/C", "F2": "outputs/f1-architetture-2/run/F"}
JOB_STORICI = {"C2": 32166, "F2": 32169}
CHECKPOINT_STORICO_SHA256 = {  # vl_adapter.safetensors al passo 3.605 (latenza 32170)
    "C2": "099d0f0000a5e63b7083443b1703404d1f18d02dd90b1e488a844dda8a38503a",
    "F2": "332e666e46f53c4ac8b362766b06d4593f5eabc52d5814c5976a06295717aca9"}
CONSUMATI_STORICI_SHA256 = "026d2edafacd436dd94c5540059f18ba1d61923a34a75f0bf6b7de0fc05c3476"  # consumati.tsv, C e F
SEQUENZA_SHA256 = "19c2d850c6a09e1b01728962ca4e8b1faa2a201430fd3f5c04c3b39968df4ea6"  # 57.676 esposizioni, sei run
IMPRONTE_CONGELATI = {"vision": "0e5fa9b6e27aa0eef54e5342cbdf5f7c240553dc802ba79277890e3c9ff9e825",
                      "language_model": "22a99dc31f340d86cbf77a95ed303c714dad4f3d381880bd659602a3f336f84e"}
PUNTEGGIO_32171 = "outputs/f1-architetture-2/punteggio-32171/punteggi.json"
PUNTEGGIO_32171_SHA256 = "fb0096765e6d74ed6a5e2ba16a29c4bcdd0777a623a7bdf05825dfe6e66a66c3"
LATENZA_32170 = {"C2": {"ttft_s": 0.07116105351597071, "ampiezza_s": 0.00030703283846378326,
                        "parametri_visivi_attivi": 412335696},
                 "F2": {"ttft_s": 0.07422140464186669, "ampiezza_s": 0.0009162513539195116,
                        "parametri_visivi_attivi": 450356208}}  # altro job: solo descrittiva
GPU_32162_32171 = "23fa2f27-82fd-0d5c-540f-29ab2bef077a"
_P = {
    "C2": {
        "elenco-sviluppo-passo-000500.jsonl": "0a360ef5c8acbf4e0d44c454ef3dd5a6b30963d50518837b4899de61823bba77",
        "elenco-sviluppo-passo-002000.jsonl": "56493b900e27d62b33853636e34ade2fe30ea90bfbc7db06933a008235dfc3a8",
        "elenco-sviluppo-passo-003605.jsonl": "3ffb3e2cf1d69a71f0e04974947a8e226847e03f148a977708d00b9b5a496354",
        "f1-addestramento-campione-passo-003605.jsonl": "aa24f6a75f7f2ea05b5e9ba49e390adc4b1987c75f132a2415f76ac16c293bd2",
        "f1-sviluppo-campione-passo-000500.jsonl": "d3062d875c9e5e4a74e68e6690bd1a42a85de34f37b7f3dda6c77fcf760939c1",
        "f1-sviluppo-campione-passo-002000.jsonl": "35d3b63ad8634ca83006f85f037ba4f14b2674651d0051899e1763f287c5fca0",
        "f1-sviluppo-passo-003605.jsonl": "63949e8e6d72f78e1e288c2e7f2686a99d46e2c1675ca3a606139b2c21314ba0",
        "lettere-sviluppo-passo-000500.jsonl": "d3ff2c3ea6526edd4dc70f160ae1164f8debaa6e3d4dd6885c1928a812bf92e7",
        "lettere-sviluppo-passo-002000.jsonl": "b2531f721add6dad2c11cef52c202c3c650033fbd3d36d1779d8bc5788da5945",
        "lettere-sviluppo-passo-003605.jsonl": "a132a75c489b6637cdd5b91d4b49144a9fd37336ec42b2793a5a82d8359080d9",
        "mm-sviluppo-passo-000500.jsonl": "8775f18cb20e0b43f074e2bc25d91860d9d10898d1793f2de56c4023bcaf8a83",
        "mm-sviluppo-passo-002000.jsonl": "96ab616356ce38c526b763e7b0662df1c923b88824dad63bfbdd1a382e805a1a",
        "mm-sviluppo-passo-003605.jsonl": "db628d2e2b12baf50f1864c5442d7650411ae4457826cc1e76b1e7ecdb13cbd0",
        "mm-sviluppo-stile-nuovo-passo-000500.jsonl": "d9be241b5f3b2ab0d4d08fc9e9e2bcc0ae010f5a1eaad536334dcc62ef09c052",
        "mm-sviluppo-stile-nuovo-passo-002000.jsonl": "e262521b7082ed478e35963c47bafd98805c1343c369353919a57e8644836431",
        "mm-sviluppo-stile-nuovo-passo-003605.jsonl": "45496bc18e995b51a277653c0440fd688b7af0552910ad55f43839be1ec2a48e",
        "pilota-sviluppo-passo-000500.jsonl": "dab5a84d002b551fbc48b9d083754e1f031b987fb02d281b266563cf535cb3b2",
        "pilota-sviluppo-passo-002000.jsonl": "113bc745bfc82f64e3570890f260ecfd6c7a7b1c09ab9dbf4708240591539539",
        "pilota-sviluppo-passo-003605.jsonl": "c189868243cab66202ee244043782e733a15866992f9e37dff6bcddf2c193c49",
        "supplemento-32090-passo-000500.jsonl": "ffc7bf8fd3b3e230c61de44a1e78557415b38620fa47d47d7db9666ee63f4ef3",
        "supplemento-32090-passo-002000.jsonl": "5fd443735466b68c7e99f994743cda2ce18826ba75c9ef114dda330c3723c1ab",
        "supplemento-32090-passo-003605.jsonl": "da704ef3232b112722cb974d65a2aaee60dcd0a4ee2095610966886960d1fcc0"},
    "F2": {
        "elenco-sviluppo-passo-000500.jsonl": "02d782489f8c18cb8e48e9200caba943e03aa959d2a01dc513f3a8aa3d8f96b3",
        "elenco-sviluppo-passo-002000.jsonl": "1b881f86a52a35c0b737bab00f9bc239aac4f3618decf5dcf60b3b4349e2a736",
        "elenco-sviluppo-passo-003605.jsonl": "f48d4b4e6f6e9a33dff8b9a5bec5bfb3b20c23ea1f2e69627eb73de42f6dca02",
        "f1-addestramento-campione-passo-003605.jsonl": "41e5fbebbed54a9be59a2c523a4aa7f4c433eed450072423c9b0949e4cea85e0",
        "f1-sviluppo-campione-passo-000500.jsonl": "215cf886799f54281a9f6340d8c320c61b957d84fa99f36c1da589b55a6f59f2",
        "f1-sviluppo-campione-passo-002000.jsonl": "97a74b445e164261e352deb3a9eb73614fa481e61790da465cb6603bf77f0ca8",
        "f1-sviluppo-passo-003605.jsonl": "c1e6138300cd9448c3cc3a87254d42fa9f600e0937a55e4bdfa14e5cad9531dc",
        "lettere-sviluppo-passo-000500.jsonl": "83230308f5876612a0b5a9aea54c8386adfcd164f7dc3ef69242ab73f9ee4074",
        "lettere-sviluppo-passo-002000.jsonl": "1f348b1fe7d3eb0b465a627249007179b4c03518093e48fd0d9fe83e3e3e0ed0",
        "lettere-sviluppo-passo-003605.jsonl": "a132a75c489b6637cdd5b91d4b49144a9fd37336ec42b2793a5a82d8359080d9",
        "mm-sviluppo-passo-000500.jsonl": "569f533b731c4a67c98374f8a7f04003844f552d869a8d48fd5b2e39e8192315",
        "mm-sviluppo-passo-002000.jsonl": "c4ffd7843e8c7af9d37c0b5f0d95a84f4604e2951862f5edf4633640db3fd501",
        "mm-sviluppo-passo-003605.jsonl": "a03107530ca1766e2eac2563f6bf0438c37ce21d5586d562a763b5ba6ce3f2d8",
        "mm-sviluppo-stile-nuovo-passo-000500.jsonl": "8bb5e6294483e0aef059df7c937fb524edd2f737fa1badc43c8d57aaead5c5ca",
        "mm-sviluppo-stile-nuovo-passo-002000.jsonl": "aece60324df73f788cf8a44351e2d072834ef11a850d67bc2c3b5900c50cdac4",
        "mm-sviluppo-stile-nuovo-passo-003605.jsonl": "c36ccae1cca27edfd4d93c02f70724b4deb84c4e000f6ce7543820f6617bd9a4",
        "pilota-sviluppo-passo-000500.jsonl": "c710baf3ce98fb264cf6cda75e0b0d370144fb83490a2877b85e0efe7ebb000b",
        "pilota-sviluppo-passo-002000.jsonl": "53010043843e34f4dbe3aaa5c0a86b681c46dc519c94c27b917c74b55f779481",
        "pilota-sviluppo-passo-003605.jsonl": "d216de41f8295b89854af160740b13ccb29a2cf0948c5ca3269ce8a75bd9d5f1",
        "supplemento-32090-passo-000500.jsonl": "0c82a6e130375aff220408827adb1cbbdef101d9d37d24dc1c15500979b6e902",
        "supplemento-32090-passo-002000.jsonl": "33a0f0485a000b59ee2051a4b770c0066786bcdb0f2a9bed64fef31fe7525ce2",
        "supplemento-32090-passo-003605.jsonl": "a417fd929d4426ab370194eb3d777196103445984daef19070310b6347f31e95"}}
PREDIZIONI_STORICHE_SHA256 = _P  # predizioni/<file> dei run 32166 e 32169, come nel rapporto 32162-32171

# ---------------------------------------------------------------- confronti e componenti in evidenza
CONFRONTI = (("C3", "C2"), ("F3", "F2"), ("F3", "C3"))
CONFRONTI_DESCRITTIVI = (("F2", "C2"),)  # riproduce F − C del §22.10
COORDINATE = S.nome("geometria", "pilota-sviluppo", "coords")
PAGINE = tuple(S.nome("pagine", p, t) for p in S.STILI for t in S.COMPITI_MM["pagine"])
MAX_NUOVI_TOKEN = 32  # limite della generazione: un'uscita senza EOS con 32 token l'ha raggiunto
QUASI_PAREGGIO = 0.125  # distanza fra i primi due logit sotto cui un disaccordo bf16 col generate() è ammesso

LATENZA = {**S.LATENZA,
           "modelli": "i due checkpoint finali nuovi (C3, F3, passo 3.605) e, come riferimento descrittivo nella stessa "
                      "rotazione, i due finali storici (C2 del 32166, F2 del 32169), caricati insieme nello stesso job "
                      "sulla stessa H100",
           "ordine": "nel giro k le varianti nell'ordine C3, F3, C2, F2 ruotato di k posizioni; dentro la variante gli "
                     "ingressi nell'ordine del campione, ciascuno ripetuto `ripetizioni` volte di fila",
           "controllo": "il primo token di ogni misura cronometrata (l'argmax calcolato dentro il tempo misurato) è "
                        "uguale a quello di generate() con un token nuovo sullo stesso ingresso, salvo quasi-pareggi "
                        "bf16 (distanza fra i primi due logit della misura ≤ 0,125, calcolata dopo la fine del tempo)",
           "regola": "solo C3 e F3; C2 e F2 non entrano nella regola"}

CRITERIO = {
    "varianti": {v: {"config": CONFIG[v], "blocco": ARCHITETTURA[v][0], "rami": [list(r) for r in ARCHITETTURA[v][1]],
                     "reiniezione": ARCHITETTURA[v][2], "norma_rami": ARCHITETTURA[v][3],
                     "elementi_gamma_beta_per_ramo": ELEMENTI_NORM_RAMI[ARCHITETTURA[v][3]]} for v in VARIANTI},
    "storici": {"run": RUN_STORICI, "job": JOB_STORICI, "checkpoint_sha256": CHECKPOINT_STORICO_SHA256,
                "punteggio": PUNTEGGIO_32171, "punteggio_sha256": PUNTEGGIO_32171_SHA256},
    "risposte": S.CRITERIO["risposte"],
    "primario": S.CRITERIO["primario"],
    "confronti": [f"{a}−{b}" for a, b in CONFRONTI],
    "confronti_descrittivi": [f"{a}−{b}" for a, b in CONFRONTI_DESCRITTIVI],
    "in_evidenza": {"pagine": "famiglia, i due stili e i sei componenti compito × stile", "coordinate": COORDINATE},
    "a_parte": "PlotQA (64) e UniMER (60), con le uscite senza EOS che raggiungono il limite di 32 token; passi 500 e "
               "2.000; sviluppo v4, elenco delle lettere, coppie a domanda identica, 106 esempi del training",
    "regola": ["fra C3 e F3: riferimento = primario maggiore",
               "l'altra è ammessa con primario ≥ riferimento − 3 punti e ogni famiglia ≥ riferimento − 5 punti",
               "fra le ammesse la latenza al primo token più bassa",
               "entro la variabilità delle misure ripetute: meno parametri visivi attivi, poi primario maggiore"],
    "bootstrap": S.CRITERIO["bootstrap"],
    "latenza": LATENZA,
    "limite": "un solo seme di training; il confronto con le storiche misura insieme il cambio delle statistiche di "
              "normalizzazione (per patch contro blocco 2×2) e il passaggio a coefficienti affini distinti per posizione",
    "solo_sviluppo": True,
}


def registrate() -> bool:
    """Config e pesi iniziali nuovi registrati (sha256 non nulli)."""
    return all(CONFIG_SHA256[v] and INIZIALE_SHA256[v] for v in NUOVE)


# ---------------------------------------------------------------- bootstrap con i componenti

def bootstrap_componenti(cont: dict[str, dict[str, dict]], repliche: int = S.REPLICHE,
                         seme: int = S.SEME_BOOTSTRAP) -> tuple[dict, dict]:
    """Come f1_selezione.bootstrap (stesso generatore, stesso ordine dei componenti e delle estrazioni, quindi le stesse
    repliche dei punteggi), più i tassi di ogni componente per replica. Restituisce ({variante: {punteggio: array}},
    {variante: {componente: array}})."""
    import numpy as np

    varianti = sorted(cont)
    nomi = sorted(cont[varianti[0]])
    if any(sorted(cont[v]) != nomi for v in varianti):
        raise ValueError("componenti diversi fra le varianti")
    rng = np.random.default_rng(seme)
    tot = {v: {} for v in varianti}
    comp = {v: {} for v in varianti}
    for n in nomi:
        nn = np.asarray(cont[varianti[0]][n]["n"])
        if any(cont[v][n]["n"] != cont[varianti[0]][n]["n"] for v in varianti):
            raise ValueError(f"{n}: grappoli diversi fra le varianti")
        idx = rng.integers(0, len(nn), size=(repliche, len(nn)))
        n_rep = nn[idx].sum(axis=1).astype(float)
        for v in varianti:
            c_rep = np.asarray(cont[v][n]["c"])[idx].sum(axis=1).astype(float)
            tot[v][n] = (c_rep, n_rep)
            comp[v][n] = c_rep / n_rep
    return {v: S.punteggi(tot[v]) for v in varianti}, comp


def tassi_esatti(cont_v: dict[str, dict]) -> dict:
    """Tasso esatto (Fraction) di ogni componente di una variante."""
    return {n: Fraction(c["totale_c"], c["totale_n"]) for n, c in cont_v.items()}


def per_stile(tassi: dict) -> dict:
    """Per famiglia multimodale e stile, la media dei tassi dei compiti presenti (Fraction con i tassi esatti, array con
    le repliche di bootstrap_componenti): le due metà del punteggio di famiglia."""
    out = {}
    for f, compiti in S.COMPITI_MM.items():
        for p, stile in S.STILI.items():
            q = [tassi[S.nome(f, p, t)] for t in compiti if S.nome(f, p, t) in tassi]
            out[f"{f}|{stile}"] = sum(q[1:], q[0]) / len(q)
    return out


def ic_componente(cont: dict[str, dict], nome_comp: str, x: str, y: str, repliche: int = S.REPLICHE,
                  seme: int = S.SEME_BOOTSTRAP) -> list[float]:
    """IC95 della differenza X − Y del solo componente col generatore ripartito dal seme (metodo delle tabelle per
    componente del rapporto 32162-32171, analisi.py): confrontabile con quelle tabelle."""
    import numpy as np

    rng = np.random.default_rng(seme)
    n = np.asarray(cont[x][nome_comp]["n"])
    cx, cy = np.asarray(cont[x][nome_comp]["c"]), np.asarray(cont[y][nome_comp]["c"])
    idx = rng.integers(0, len(n), size=(repliche, len(n)))
    d = (cx[idx].sum(1) - cy[idx].sum(1)) / n[idx].sum(1)
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def differenze_componenti(cont: dict[str, dict], rep_comp: dict[str, dict], confronti, nomi=None) -> dict:
    """Per confronto X−Y e componente: conteggi, differenza dei tassi esatti, IC95 percentile appaiato e quota di
    repliche sopra zero (stesse repliche del bootstrap dei punteggi), più l'IC95 del solo componente (ic_componente)."""
    import numpy as np

    nomi = sorted(nomi or next(iter(cont.values())))
    out = {}
    for x, y in confronti:
        row = {}
        for n in nomi:
            cx, cy = cont[x][n], cont[y][n]
            d = rep_comp[x][n] - rep_comp[y][n]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[n] = {x: [cx["totale_c"], cx["totale_n"]], y: [cy["totale_c"], cy["totale_n"]],
                      "differenza": float(Fraction(cx["totale_c"], cx["totale_n"]) - Fraction(cy["totale_c"], cy["totale_n"])),
                      "ic95": [float(lo), float(hi)], "quota_repliche_sopra_zero": float((d > 0).mean()),
                      "ic95_solo_componente": ic_componente(cont, n, x, y)}
        out[f"{x}-{y}"] = row
    return out


def differenze_stile(stime_stile: dict[str, dict], rep_stile: dict[str, dict], confronti) -> dict:
    import numpy as np

    out = {}
    for x, y in confronti:
        row = {}
        for k in stime_stile[x]:
            d = rep_stile[x][k] - rep_stile[y][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[k] = {"differenza": float(stime_stile[x][k] - stime_stile[y][k]), "ic95": [float(lo), float(hi)],
                      "quota_repliche_sopra_zero": float((d > 0).mean())}
        out[f"{x}-{y}"] = row
    return out


# ---------------------------------------------------------------- regola fra le finaliste nuove

def scelta_finaliste(stime: dict[str, dict], latenza: dict[str, dict], parametri: dict[str, int]) -> dict:
    """Regola del §22.4 fra C3 e F3 (f1_selezione.scelta sulle due, con le lettere C e F); il risultato riporta i nomi
    della serie (C3, F3)."""
    nomi = {LETTERA[v]: v for v in NUOVE}
    sc = S.scelta({k: stime[v] for k, v in nomi.items()}, {k: latenza[v] for k, v in nomi.items()},
                  {k: parametri[v] for k, v in nomi.items()})
    mappa = lambda x: nomi.get(x, x)  # noqa: E731
    return {"riferimento": mappa(sc["riferimento"]), "ammesse": [mappa(x) for x in sc["ammesse"]],
            "escluse": {mappa(k): v for k, v in sc["escluse"].items()}, "piu_veloce": mappa(sc["piu_veloce"]),
            "pari_latenza": [mappa(x) for x in sc["pari_latenza"]], "scelta": mappa(sc["scelta"]),
            "motivo": sc["motivo"].replace(f"{sc['scelta']}:", f"{mappa(sc['scelta'])}:", 1),
            "stime": {mappa(k): v for k, v in sc["stime"].items()}, "latenza": {mappa(k): v for k, v in sc["latenza"].items()},
            "parametri_visivi_attivi": {mappa(k): v for k, v in sc["parametri_visivi_attivi"].items()}}
