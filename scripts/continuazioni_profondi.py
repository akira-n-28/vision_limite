"""Due procedure in inglese. I verificatori ripartono dalle stringhe supervisionate."""
from fractions import Fraction as Q
from math import comb
import re

from limite_vl.recupero_c3 import impronta, esigi


def statistica(rng, caso, media):
    n, m = rng.sample(range(8, 33), 2)
    a, b, c = rng.sample(range(15, 81), 3)
    r, s = rng.sample(range(2, 7), 2)
    A, B = rng.sample(["Red", "Blue", "Green", "Gold"], 2)
    if caso == "trasferimento":
        # Si scambiano due gruppi disgiunti di studenti. Punteggi individuali invariati.
        entra = rng.choice([False, True])
        u, v = (s, r) if entra else (r, s)
        f = n-u+v
        x = f*b-n*a+s*c if entra else n*a+s*c-f*b
        if min(x, n*a-(s*c if entra else x)) <= 0 or x < r or n*a-(s*c if entra else x) < n-u:
            return
        if entra:
            dati = f"{u} students with mean {c} leave and {v} others join"
            chi = "newcomers"
            rag = (f"The final size is {n} - {u} + {v} = {f}. The leavers took {u} * {c} = {u*c} points, "
                   f"leaving {n} * {a} - {u*c} = {n*a-u*c}. The new total is {f} * {b} = {f*b}. "
                   f"Only the newcomers account for the difference, {f*b} - {n*a-u*c} = {x}.")
        else:
            dati = f"{u} students leave and {v} others with mean {c} join"
            chi = "leavers"
            rag = (f"The class now has {n} - {u} + {v} = {f} students and {f} * {b} = {f*b} points. "
                   f"Undo the arrivals first. They added {v} * {c} = {v*c}, so the remaining students "
                   f"had {f*b} - {v*c} = {f*b-v*c}. The leavers took {n} * {a} - {f*b-v*c} = {x}.")
        q = (f"A class of {n} students has a mean score of {a}. Then {dati}. "
             f"The mean becomes {b}. What was the {'mean' if media else 'total'} score of the {chi}?")
        den = r
    else:
        f = m+r
        moved = n*a-(n-r)*b
        x = f*c-moved
        if moved < r or x < m:
            return
        q = (f"Team {A} has {n} players averaging {a} points. Team {B} has {m} players. "
             f"After {r} players move from {A} to {B} with their points, {A} averages {b} and {B} averages {c}. "
             f"Find the original {'mean' if media else 'total'} points for team {B}.")
        rag = (f"{A} retains {n} - {r} = {n-r} players with {n-r} * {b} = {(n-r)*b} points. "
               f"The movers carried {n} * {a} - {(n-r)*b} = {moved}. "
               f"{B} now has {m} + {r} = {f} players with {f} * {c} = {f*c} points. "
               f"Subtract the transfer to recover its initial total, {f*c} - {moved} = {x}.")
        den = m
    if media:
        rag += f" Divide by the original {den} players." if caso == "iniziale" else f" Divide by the {den} {chi}."
    return q, rag, Q(x, den if media else 1)


def match(pattern, s):
    m = re.fullmatch(pattern.replace("#", r"([1-9]\d*)"), s)
    esigi(m, "grammatica della domanda o della traccia")
    return m.groups()


def verifica_statistica(q, rag, y):
    """Sostituisce la risposta, anche frazionaria, e controlla ogni identità di bilancio."""
    if q.startswith("Team "):
        A,n,a,B,m,r,D,E,F,b,H,c,t,I = match(
            r"Team (\w+) has # players averaging # points\. Team (\w+) has # players\. "
            r"After # players move from (\w+) to (\w+) with their points, (\w+) averages # and (\w+) averages #\. "
            r"Find the original (mean|total) points for team (\w+)\.", q)
        n,a,m,r,b,c = map(int,(n,a,m,r,b,c))
        esigi(A!=B and A==D==F and B==E==H==I and n>r and m>0 and len({a,b,c})==3,"gruppi o unicità")
        iniz = y*(m if t=="mean" else 1)
        tot = (m+r)*c
        mov = tot-iniz
        esigi(iniz.denominator==1 and iniz>=m and mov>=r and mov+(n-r)*b==n*a,"conservazione")
        p = (rf"{A} retains # - # = # players with # \* # = # points\. The movers carried # \* # - # = #\. "
             rf"{B} now has # \+ # = # players with # \* # = # points\. "
             r"Subtract the transfer to recover its initial total, # - # = #\.")
        vals = [n,r,n-r,n-r,b,n*a-mov,n,a,n*a-mov,mov,m,r,m+r,m+r,c,tot,tot,mov,iniz]
        caso, forma, den = "iniziale", "due gruppi", m
        ident = [n,n*a,m,int(iniz),r,int(mov)]
        divisione = r" Divide by the original # players\."
    else:
        entra = "newcomers" in q
        flusso = ("# students with mean # leave and # others join" if entra else
                  "# students leave and # others with mean # join")
        chi = "newcomers" if entra else "leavers"
        n,a,u,h,j,b,t = match(r"A class of # students has a mean score of #\. Then "+flusso+
                              r"\. The mean becomes #\. What was the (mean|total) score of the "+chi+r"\?",q)
        n,a,u,h,j,b = map(int,(n,a,u,h,j,b))
        v,c = (j,h) if entra else (h,j)
        esigi(n>u and u!=v and len({a,b,c})==3, "numerosità o dati ridondanti")
        den = v if entra else u
        x = y*(den if t=="mean" else 1)
        persi, nuovi = (u*c,x) if entra else (x,v*c)
        f = n-u+v
        rem = n*a-persi
        esigi(x.denominator==1 and x>=den and rem>=n-u and rem+nuovi==f*b,"sostituzione")
        if entra:
            p = (r"The final size is # - # \+ # = #\. The leavers took # \* # = # points, "
                 r"leaving # \* # - # = #\. The new total is # \* # = #\. "
                 r"Only the newcomers account for the difference, # - # = #\.")
            vals = [n,u,v,f,u,c,persi,n,a,persi,rem,f,b,f*b,f*b,rem,x]
        else:
            p = (r"The class now has # - # \+ # = # students and # \* # = # points\. "
                 r"Undo the arrivals first\. They added # \* # = #, so the remaining students "
                 r"had # - # = #\. The leavers took # \* # - # = #\.")
            vals = [n,u,v,f,f,b,f*b,v,c,nuovi,f*b,nuovi,rem,n,a,rem,x]
        caso, forma = "trasferimento", chi
        ident = sorted([(n,n*a,u,int(persi)),(f,f*b,v,int(nuovi))])
        divisione = rf" Divide by the # {chi}\."
    if t=="mean":
        p += divisione
        vals.append(den)
    esigi(list(map(int,match(p,rag)))==vals, "passaggi statistici")
    # Catena: numerosità -> totale -> trasferimento o residuo -> incognita.
    return ident, dict(caso=caso,schema=forma+" "+t,intermedi=4+int(caso=="iniziale")+int(t=="mean"),catena=3,
                       operazioni=7+int(t=="mean"))


def canonica(w,h,a,b):
    varianti = []
    for _ in range(2):
        varianti += [(w,h,*sorted((a,b))), (w,h,*sorted((w-x,h-y) for x,y in (a,b)))]
        w,h,a,b = h,w,a[::-1],b[::-1]
    return min(varianti)


def dp(w,h,bloccati=()):
    r = [0]*(w+1)
    r[0] = 1
    for j in range(h+1):
        for i in range(w+1):
            if (i,j) in bloccati:
                r[i] = 0
            elif i:
                r[i] += r[i-1]
    return r[-1]


def cammini(rng,caso,variante):
    w,h = rng.sample(range(5,15),2)
    a,b = sorted(rng.sample([(i,j) for i in range(1,w) for j in range(1,h)],2))
    ordine = a[1]<=b[1]
    if ordine!=(caso=="ordinati"):
        return
    u,v = rng.sample([a,b],2)
    inizio = ("How many lattice paths go" if variante else "How many grid paths lead")
    q = (f"{inizio} from (0, 0) to ({w}, {h}) using only unit steps right or up, "
         f"without visiting {u} or {v}?")
    def tratto(p,s):
        x,y = s[0]-p[0],s[1]-p[1]
        k = comb(x+y,x)
        return f"C({x+y},{x}) = {k}", k
    o,d = (0,0),(w,h)
    tot,n = tratto(o,d)
    rag = f"Choose positions for right steps. Unrestricted: {tot}.\n"
    conteggi = []
    for p in (a,b):
        l,i = tratto(o,p)
        r,j = tratto(p,d)
        conteggi.append(i*j)
        rag += f"Through {p}: {l} before and {r} after, giving {i} * {j} = {i*j}.\n"
    if ordine:
        l,i = tratto(o,a)
        m,j = tratto(a,b)
        r,k = tratto(b,d)
        inter = i*j*k
        rag += (f"Both coordinates are nondecreasing from {a} to {b}, so only this order works. "
                f"The middle segment gives {m}. Both: {i} * {j} * {k} = {inter}.\n")
    else:
        inter = 0
        rag += "The point farther right is lower. Either order requires a backward step, so the overlap is 0.\n"
    x,y = conteggi
    rag += f"Subtract both counts and restore the overlap once: {n} - {x} - {y} + {inter}."
    return q,rag,n-x-y+inter


def verifica_cammini(q,rag,y):
    pat = r"\((\d+), (\d+)\)"
    w,h,x,u,z,v = map(int, match(r"(?:How many lattice paths go|How many grid paths lead) from \(0, 0\) "
        r"to "+pat+r" using only unit steps right or up, without visiting "+pat+" or "+pat+r"\?",q))
    a,b = sorted([(x,u),(z,v)])
    esigi(a!=b and all(0<i<w and 0<j<h for i,j in (a,b)), "ostacoli interni")
    n = dp(w,h)
    s,t = dp(w,h,[a]),dp(w,h,[b])
    esigi(0<y==dp(w,h,[a,b])<min(s,t) and max(s,t)<n, "DP, unicità o ostacolo inutile")
    inter = n-s-t+y
    l1,l2,l3,l4,l5 = rag.splitlines()
    def segmento(x,y):
        return [x+y,x,dp(x,y)]
    binom = r"C\((\d+),(\d+)\) = #"
    esigi(list(map(int,match(r"Choose positions for right steps\. Unrestricted: "+binom+r"\.",l1)))
          ==segmento(w,h),"totale")
    for p,line,tot in ((a,l2,n-s),(b,l3,n-t)):
        i,j = p
        f,g = segmento(i,j),segmento(w-i,h-j)
        m = match(r"Through "+pat+": "+binom+" before and "+binom+r" after, giving # \* # = #\.",line)
        esigi(list(map(int,m))==[i,j,*f,*g,f[-1],g[-1],tot],"tratti")
    if inter:
        dx,dy = b[0]-a[0],b[1]-a[1]
        esigi(min(dx,dy)>=0,"ordine")
        m = match("Both coordinates are nondecreasing from "+pat+" to "+pat+
                  r", so only this order works\. The middle segment gives "+binom+r"\. Both: # \* # \* # = #\.",l4)
        esigi(list(map(int,m))==[*a,*b,*segmento(dx,dy),dp(*a),dp(dx,dy),dp(w-b[0],h-b[1]),inter],"intersezione")
    else:
        esigi(a[1]>b[1] and l4=="The point farther right is lower. Either order requires a backward step, "
              "so the overlap is 0.", "ordine impossibile")
    m = match(r"Subtract both counts and restore the overlap once: # - # - # \+ (\d+)\.",l5)
    esigi(list(map(int,m))==[n,n-s,n-t,inter],"inclusione-esclusione")
    return canonica(w,h,a,b), dict(caso="ordinati" if inter else "incomparabili",
        schema=q.split(" from")[0],intermedi=9 if inter else 7,catena=2,operazioni=13 if inter else 9)


def verifica(r):
    m = re.fullmatch(r"\\boxed\{(\d+(?:/[1-9]\d*)?)\}",r["risposta"])
    esigi(m and r["png"] is None, "risposta")
    y = Q(m[1])
    t = r["compito"].split("/")[1]
    ident,meta = {"statistica":verifica_statistica,"cammini":verifica_cammini}[t](
        r["domanda"],r["reasoning_content"],y)
    esigi(str(y)==m[1] and str(y) not in re.findall(r"\d+",r["domanda"]), "copia o formato")
    return impronta([t,ident]),meta
