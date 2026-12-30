"""Specifica chiusa della calibrazione 9e18747. Nessun campo scientifico libero."""
import json
import re
from pathlib import Path

from . import provenance as P
from .piano import Piano

FASE = "continuazioni-tecniche/1"
SEME = 20261229
LOTTI = (0, 1, 2, 3, 4, 59, 139, 5, 6, 7, 8, 9, *range(12, 24))
INDICI = {
    "33652": "6bc356a9bbfad34e4a437b8385105a59e2b41b8a3bc5bd0dd8babfe9e0183657",
    "33653": "b365e1065948aba157ef488b8c5cae18ae90fcb128319d7dad74b9df4045ddc8",
    "33654": "d543a6b3445047acb054d7cad8c3b6a17ff515a2bdac093dbc2953023d9843c3",
}
ORIGINI = {
    "diretto": ("mv-diretto-esplicita", "696f847b2cecf89c7efe72c57b6cf2d28e99c0ca05cee3a134b1465d6111e8b7",
                "0236fe7d8161dabf385d2e15f7d028c59306137cea2f41d751675494a69467b4"),
    "c3": ("mv-c3-esplicita", "d5f17ff32007068b25be1e1841d4be3ff73024a5c476abd0eb2f001f42784e06",
           "c984595057d3d1b1fd81b27046600b3b9cafe2cf3eaebd9e1b37b3c3ea0c8c6e"),
    "memoria": ("mv-sviluppo-1024-re", "45722a4bd2903794f2070de062a21eb625dd4cc1f2fd78a8949721c75d7e49bb",
                "01574a9e9acad31bc7633cdf20e5339dbd593124e2716bb4c165e22c3ca53525"),
}
BASE = "${OUTPUT_ROOT}/tecnica-9e18747"


def specifica(via, regime, bivio=None):
    if via not in ORIGINI or regime not in ("R0", "R1", "R2"):
        raise ValueError("via o regime")
    if regime == "R2":
        if not isinstance(bivio, str) or not re.fullmatch("[0-9a-f]{64}", bivio):
            raise ValueError("impronta del bivio")
    elif bivio is not None:
        raise ValueError("bivio fuori R2")
    padre, digest, adapter = ORIGINI[via]
    f = Path(__file__).resolve().parents[2]/"config/runs"/(padre+".json")
    if P.sha256_file(f) != digest:
        raise ValueError("ricetta del genitore")
    r = json.loads(f.read_text())
    nome = f"tecnica-{via}-{regime}"
    r.update(formato=FASE, nome=nome, fase=regime, via=via, bivio=bivio,
             scopo="calibrazione tecnica 9e18747", destinazione=BASE+"/"+nome,
             corpus=dict(percorso="${OUTPUT_ROOT}/recupero-c3/33652", indici=INDICI.copy()))
    r["modello"]["adapter_iniziale"] = dict(percorso="${OUTPUT_ROOT}/runs/"+padre+"/checkpoint/passo-008192",
                                           sha256=adapter, origine=digest)
    r["piano"].update(seme=SEME, lotti=list(LOTTI))
    a = r["addestramento"]
    a.update(contratto="continuazioni-v1", lr=5e-5, warmup_passi=4, esempi_per_microbatch=2,
             diagnostica_tensori_ogni_passi=0, checkpoint_ogni_passi=0,
             salvataggi=[8 if regime == "R2" else 4, 24],
             basi=dict(violetto=[1e-5, 24], siglip2=[2e-6, 20]))
    a["ottimizzatore"]["normuon"]["lr"] = 6e-4
    r["valutazione"].update(valuta_ai_passi=[], max_nuovi_token=0)
    return r


def tecnica(via, regime, modo, bivio=None):
    """Solo copie 57d61b9. La regia richiede anche il permesso numerico della cella."""
    r = specifica(via,regime,bivio)
    if via!="memoria" and regime!="R2" or modo not in ("stretta","math") or regime=="R2" and modo!="math":
        raise ValueError("cella o modo non candidabile")
    r.update(scopo="calibrazione tecnica 57d61b9",destinazione="${OUTPUT_ROOT}/tecnica-57d61b9/"+r["nome"],
             numerica=dict(modo=modo,dal=5 if regime=="R2" else 1,intervallo="forward_backward e accumulo",
                determinismo=modo=="stretta",warn_only=False,CUBLAS_WORKSPACE_CONFIG=None,
                sdpa_math_torre=list(range(25)) if regime=="R2" else [],
                sdpa_math_lettori=[3,15,27,39] if via=="memoria" and modo=="math" else [],
                prefisso_storico=via!="memoria",imposti=["bf16","fp32"]))
    return r


RADICE = "tecnica-e0abdbb"
MODO = "stretta-posizionale"
BIVI = {
    "diretto":"2d108b20b2c364374aa67052149baa179e2b2770e9648956137fe9016acc11af",
    "c3":"20c4b706dc180a9323d9a3717d4316d4671af9cf05e15afe58e17330cfe69819",
    "memoria":"90a2dfc0192faea2ebcb6e449ee7d5be6db47d7a161fb82f73588b3d8592a0e4",
}


def radice_r1(via):
    return "tecnica-57d61b9" if via=="memoria" else "tecnica-9e18747"


def r2(via):
    if via not in BIVI:
        raise ValueError("via R2")
    r = specifica(via,"R2",BIVI[via])
    politica = dict(modo=MODO,dal=5,intervallo="forward_backward e accumulo",
                    determinismo=True,warn_only=False,CUBLAS_WORKSPACE_CONFIG=None,
                    interpolazione="nativa antialias, Ht g W FP32",imposti=["bf16","fp32"],
                    radice=RADICE,prefisso_storico=via!="memoria",
                    prefisso=dict(radice=radice_r1(via),passo=4,manifesto=BIVI[via],
                                  indice="33680" if via=="memoria" else "33672"))
    r.update(scopo="calibrazione tecnica e0abdbb",numerica=politica,
             destinazione="${OUTPUT_ROOT}/"+RADICE+"/"+r["nome"])
    return r


def valida(r):
    if r.get("autorizzazione")==REPLAY:
        a = r.get("replay",{})
        attesa = replay(r.get("via"),r["vincoli"],a.get("job"),a.get("dose"))
    elif r.get("autorizzazione")==SCIENZA:
        attesa = scientifica(r.get("via"),r.get("fase"),r["vincoli"],r.get("bivio"))
    elif "vincoli" in r:
        attesa = candidato(r.get("via"),r.get("fase"),r["vincoli"],r.get("bivio"))
    elif "numerica" in r:
        if not isinstance(r["numerica"],dict):
            raise ValueError("politica numerica")
        modo = r["numerica"].get("modo")
        attesa = r2(r.get("via")) if modo==MODO else tecnica(r.get("via"),r.get("fase"),modo,r.get("bivio"))
    else:
        attesa = specifica(r.get("via"), r.get("fase"), r.get("bivio"))
    if json.dumps(r, sort_keys=True) != json.dumps(attesa, sort_keys=True):
        raise ValueError("specifica tecnica o origine diversa")
    return r


def piano(lotti):
    return Piano(SEME, 1, 8, 1, tuple(tuple(r["id"] for r in lotti[j]) for j in LOTTI))


NUOVA = "tecnica-8471fb9"
SCENARIO = dict(totale=1024,bivio=128,comuni=51,torre=45)
COMPRESSO = dict(totale=24,bivio=4,comuni=4,torre=4)
SOGLIE = dict(collegamenti=1.,violetto=1.,siglip2=1.)


def calendario(cfg):
    return cfg.get("numerica",{}).get("calendario",COMPRESSO)


def candidato(via,fase,vincoli,bivio=None):
    return _v2(via,fase,vincoli,bivio,False)


def _v2(via,fase,vincoli,bivio,scientifico):
    """Le impronte dinamiche devono inoltre coincidere con l'ammissione CPU in guardia."""
    r = specifica(via,fase,bivio)
    h = lambda x:isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x)
    if not isinstance(vincoli,dict) or set(vincoli)!={"dati","piano","indici","flusso","contratto","selezione","lotti"}:
        raise ValueError("vincoli")
    ids = [vincoli[k] for k in ("dati","piano")]
    lotti = vincoli["lotti"]
    if not (all(isinstance(j,str) and j.isdigit() and int(j)>33693 for j in ids) and len(set(ids))==2
            and set(vincoli["indici"])==set(ids) and all(h(x) for x in vincoli["indici"].values())
            and all(h(vincoli[k]) for k in ("flusso","contratto","selezione"))
            and all(type(j)==int for j in lotti)
            and (lotti==list(range(2048)) if scientifico else
                 len(lotti)==len(set(lotti))==24 and all(0<=j<1024 for j in lotti))):
        raise ValueError("piano o provenienza")
    r.update(scopo="calibrazione tecnica 8471fb9",vincoli=vincoli,
             destinazione=BASE.replace("tecnica-9e18747",NUOVA)+"/"+r["nome"],
             numerica=dict(modo=MODO if fase=="R2" else "stretta",dal=5 if fase=="R2" else 1,
                 determinismo=True,warn_only=False,CUBLAS_WORKSPACE_CONFIG=None,imposti=["bf16","fp32"],
                 prefisso_storico=False,calendario=COMPRESSO.copy(),soglie=SOGLIE.copy()))
    r["corpus"] = dict(percorso=r["corpus"]["percorso"].replace("33652",ids[0]),indici=vincoli["indici"])
    r["piano"].update(seme=2026122902,lotti=lotti)
    r["addestramento"].update(contratto="continuazioni-v2",loss="chunked_ce")
    return r


SCIENZA = "scienza-360dec1"
LUNGO = dict(totale=2048,bivio=256,comuni=102,torre=90)


def scientifica(via,fase,vincoli,bivio=None):
    if (not isinstance(vincoli,dict) or vincoli.get("lotti")!=list(range(2048)) or
            not all(str(vincoli.get(k,"")).isdigit() and int(vincoli[k])>33741 for k in ("dati","piano"))):
        raise ValueError("piano scientifico")
    # Riusa la validazione dei digest v2. La calibrazione rifiuta ancora il piano lungo.
    r = _v2(via,fase,vincoli,bivio,True)
    nome = f"scienza-{via}-{fase}"
    r.update(autorizzazione=SCIENZA,nome=nome,vincoli=vincoli,scopo="continuazione scientifica 360dec1",
             destinazione=BASE.replace("tecnica-9e18747",SCIENZA)+"/"+nome)
    r["piano"].update(seme=2026122903,lotti=vincoli["lotti"])
    r["numerica"].update(calendario=LUNGO.copy(),dal=257 if fase=="R2" else 1,scientifico=True)
    r["addestramento"].update(warmup_passi=102,salvataggi=[256,1024,2048] if fase=="R1" else [1024,2048],
                              basi=dict(violetto=[1e-5,2048],siglip2=[2e-6,1792]))
    return r


REPLAY = "replay-5e0b483"


def replay(via,vincoli,job,dose):
    from .recupero_c3 import impronta
    f = Path("config/replay_immagini.json")
    c = json.loads(f.read_bytes())
    if not (isinstance(job,str) and job.isdigit() and int(job)>33766 and type(dose)==int and dose in (0,1)
            and c["versione"]==REPLAY and impronta(vincoli)==c["vincoli"] and vincoli["flusso"]==c["piano"]
            and c["micro"]==[[0,6],[1,7],[2,3],[4,5]]):
        raise ValueError("origine o dose del replay")
    r = scientifica(via,"R1",vincoli)
    nome = ("replay-" if dose else "parita-")+via+"-R1"
    r.update(autorizzazione=REPLAY,nome=nome,scopo="R1 con grafico estraneo" if dose else "parità R1 passo 1",
             destinazione="${OUTPUT_ROOT}/"+REPLAY+"/"+nome,
             replay=dict(dose=dose,job=job,config=P.sha256_file(f),viste=c["firme"]["viste"],micro=c["micro"]))
    return r
