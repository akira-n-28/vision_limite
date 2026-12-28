from dataclasses import replace
from fractions import Fraction as Q
import unittest

import matrice_pannello as M

FREQ = {"apertura":set(M.G.APERTURE),"pendenza":set(M.G.PENDENZE)}


class Pannello(unittest.TestCase):
    def test_pendenza(self):
        a = M.G.Istanza((-3,-3),(1,1),(0,6),(4,-6))
        b = replace(a,B=(4,-5))
        t = "pendenza"
        M.coppia(a,b,t,FREQ,M.SENSIBILE[t])
        self.assertEqual(M.gold(a),dict(somma="-18",prodotto="-27"))
        self.assertEqual(M.gold(b),dict(somma="-17",prodotto="-27"))
        for altro,regola in [(replace(b,A=(0,5)),M.SENSIBILE[t]),(b,M.SENSIBILE["apertura"])]:
            with self.assertRaises(ValueError):
                M.coppia(a,altro,t,FREQ,regola)

    def test_apertura(self):
        a = M.G.Istanza((1,-3),(-2,6),(-2,-5),(1,1))
        b = replace(a,P=(-2,3))
        M.coppia(a,b,"apertura",FREQ,M.SENSIBILE["apertura"])
        self.assertEqual(M.gold(a),dict(somma="4",prodotto="-1"))
        self.assertEqual(M.gold(b),dict(somma="5",prodotto="-2"))
        self.assertEqual(b.a,Q(6,9))
        with self.assertRaises(ValueError):
            M.coppia(a,b,"apertura",dict(FREQ,apertura=FREQ["apertura"]|{Q(2,3)}),M.SENSIBILE["apertura"])

    def test_ordine(self):
        for t in M.TIPI:
            for n in (4,16,32):
                self.assertEqual(sum(M.posizione(t,j,"sviluppo") for j in range(n)),n//2)

    def test_quote_e_intervallo(self):
        for m,n,s in [(11,10,"fattibilità"),(16,16,"parziale"),(31,30,"parziale"),(32,32,"pieno")]:
            self.assertEqual(M.quota(32,m),(n,s))
        p = M.PIANO["pendenza"]
        self.assertEqual(p,dict(inizio=12000,fine_esclusa=72000,massimo_disegni=1800,quota=21))
        self.assertEqual(p["inizio"],M.PROTOCOLLO["candidati"]["pendenza"])
        from unittest.mock import patch
        with patch.object(M.G,"campiona",return_value=None) as g:
            self.assertFalse(list(M.candidati("pendenza","tecnica",12002,FREQ,set(),M.Counter(),12000)))
            self.assertEqual([x.args[0].split("/")[-1] for x in g.call_args_list],["12000","12001"])

    def test_selettore(self):
        from unittest.mock import patch
        a = M.G.Istanza((-3,-3),(1,1),(0,6),(4,-6),stile={"font_family":"DejaVu Sans"})
        b = replace(a,B=(4,-5))
        t = "pendenza"
        termini = M.varieta(a,b,t,FREQ,-5)
        c = M.contatori(t,FREQ,[("x",-5,a,b,[])]*11)
        self.assertEqual([c[j,x] for j,x in enumerate(termini)],[11]*8)
        self.assertEqual(M.preferenze(a,b),(False,True))
        self.assertEqual(M.preferenze(a,replace(a,B=(4,-2))),(False,False))
        def esegui(pool,inizio=1,quota=1,massimo=4):
            with patch.object(M,"candidati",return_value=pool),patch.object(M,"coppia"), \
                 patch.object(M.R.D,"disegna",side_effect=[("",b"x"),("",b"y")]):
                return M.seleziona(t,"tecnica",5,quota,FREQ,set(),inizio=inizio,massimo=massimo)
        pool = [(str(j),(str(j),-5,a,b,set(),termini,delta)) for j,delta in enumerate((0,0,0,0,1))]
        for seq in (pool,list(reversed(pool))):
            with patch.object(M,"preferenze",side_effect=[[(1,0),(0,1),(0,0),(0,0),(0,0)][int(k)] for k,_ in seq]):
                x,stat = esegui(seq)
                self.assertEqual((x[0][0],stat["arresto"]),("2","quota"))
        self.assertEqual(esegui(pool,0)[0][0][0],"0")
        self.assertEqual(esegui(pool,quota=2,massimo=1)[1]["arresto"],"limite disegni")
        self.assertEqual(esegui(pool[:1],quota=2)[1]["arresto"],"esaurimento")

    def test_impronte(self):
        r = dict(membri=[dict(impronte=["g/a","p/b"])])
        M.unione([], [r], ["g/a","p/b"])
        for iniziali,future in [([],["g/a"]),([],["g/a","p/b","z"]),(["g/a"],["g/a","p/b"])]:
            with self.assertRaises(ValueError):
                M.unione(iniziali,[r],future)
