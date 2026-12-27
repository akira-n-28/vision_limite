"""Un solo inserto reversibile in VT. La verifica non usa il generatore."""
from fractions import Fraction as Q
import re

from . import algebra_grafico as G, algebra_grafico_correttore as K
from . import derivazioni_c3 as L, prevenzione_diagnosi as D, recupero_c3 as C
from .recupero_c3 import esigi


def estendi(i, vt):
    a, b, d = i.a, -2*i.a*i.h, i.a*i.h**2+i.k
    x = "x^2" if a == 1 else f"({a})x^2"
    righe = (f"Expanded parabola: {x} + ({b})x + ({d}).\n"
             f"Subtracting the line: {x} + (({b})-({i.m}))x + (({d})-({i.c})).\n")
    esigi(vt.count("\nSetting ") == 1, "confine VT")
    return vt.replace("\nSetting ", "\n"+righe+"Setting ")


def verifica(i, op, figura, vt, nuovo):
    """Interpola P e P-L separatamente. Controlla anche gli operandi letterali."""
    (h,k), (u,v), (x,y), (z,w) = i.V, i.P, i.A, i.B
    def p(t):
        return k + Q(v-k)*(t-h)**2/(u-h)**2
    def r(t):
        return Q((z-t)*y+(t-x)*w, z-x)
    def coeff(f):
        return (f(1)+f(-1))/2-f(0), (f(1)-f(-1))/2, f(0)
    esigi([p(h),p(u),r(x),r(z)] == [k,v,y,w], "punti")
    a,b,d = coeff(p)
    s = coeff(lambda t: p(t)-r(t))
    m,c = r(1)-r(0), r(0)
    esigi(op in G.ALGEBRICI and s == (a,b-m,d-c) and D.delta(s)>0, "scarto")
    gold = str(L.rapporto(s,op))
    fatti = G.premesse(i)
    box = "\\boxed{"+gold+"}"
    C.verifica_risposte(i,op,dict(A=box,B=fatti+"\n"+box,C=vt if figura else fatti+"\n"+vt))
    prima, dopo = vt.split("\nSetting ")
    esigi(nuovo.startswith(prima+"\n") and nuovo.endswith("Setting "+dopo), "byte VT")
    inserto = nuovo[len(prima)+1:-len("Setting "+dopo)]
    esigi(nuovo.replace(inserto,"",1)==vt, "inversione")
    exp, sub, vuoto = inserto.split("\n")
    left = exp.removeprefix("Expanded parabola: ").removesuffix(".")
    right = sub.removeprefix("Subtracting the line: ").removesuffix(".")
    esigi(not vuoto and D.polinomio(left)==(a,b,d) and D.polinomio(right)==s, "coefficienti")
    numeri = re.findall(r"-?\d+(?:/\d+)?", sub.replace("x^2","x").replace(")-(",") ("))
    testa = [] if a==1 else [a]
    esigi(numeri==list(map(str,testa+[b,m,d,c])), "operandi")
    xx = ("" if a==1 else "("+str(a)+")")+"x^2"
    esigi(exp=="Expanded parabola: %s + (%s)x + (%s)." % (xx,b,d)
          and sub=="Subtracting the line: %s + ((%s)-(%s))x + ((%s)-(%s))." % (xx,b,m,d,c), "formato")
    v = K.valuta(op,nuovo,gold)
    esigi(v==K.valuta(op,vt,gold) and v["esito"]=="corretto", "voto")
    dichiarato = L.dichiarazioni(nuovo)
    esigi(dichiarato==L.dichiarazioni(vt) and dichiarato[i.nome_parabola]==(a,b,d)
          and dichiarato[i.nome_retta]==(0,m,c), "dichiarazioni")
    analisi = D.analizza(nuovo,dict(fatti=fatti,operazione=op,gold=gold),v)
    esigi(all(analisi[k]=="esatto" for k in ("parabola","retta","polinomio","discriminante","viete")),
          "stadi")
    return inserto


def verifica_coppia(i, op, righe, nuovi, png):
    inserti = set()
    for figura, old, new in zip((True,False),righe,nuovi,strict=True):
        domanda = ("" if figura else G.premesse(i)+"\n")+G.domanda(i,op)
        esigi(old["domanda"]==domanda and old["sha256"]==png and
              new==dict(old,risposta=new["risposta"]), "ID, vista, operazione o PNG")
        inserti.add(verifica(i,op,figura,old["risposta"],new["risposta"]))
    esigi(len(inserti)==1 and nuovi[0]["risposta"]==G.premesse(i)+"\n"+nuovi[1]["risposta"], "viste")
    return inserti.pop()
