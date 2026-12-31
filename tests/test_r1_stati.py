import unittest

import r1_stati as S
from r1_piano import CFG,impronta


class Stati(unittest.TestCase):
    def test_scambio_a_parita_di_padre_e_prefisso(self):
        for via in S.A.VIE:
            a,b = via+"-R1",via+"-replay"
            x = dict(padre="padre",prefisso="piano",passo=2048,checkpoint="manifesto A",decoder="puro A")
            y = dict(x,checkpoint="manifesto B",decoder="puro B")
            def cert(c,z):
                root,run,j = CFG["stati"][c]
                return dict(cella=c,run=str(S.ARCHIVIO.parent/root/run),job=j,
                            identita=impronta(z),manifesto=z["checkpoint"])
            def verifica(c,z,k):
                return S.M.destinazione_r1(c,z,k,CFG["stati"])
            self.assertNotEqual(verifica(a,x,cert(a,x)),verifica(b,y,cert(b,y)))
            for z,k in [(x,cert(b,y)),(y,cert(b,y)),(y,cert(a,x)),
                        (x,dict(cert(a,x),manifesto="stato.pt"))]:
                with self.assertRaisesRegex(ValueError,"scambio"):
                    verifica(a,z,k)

    def test_rifiuta_ritorno_alla_visione(self):
        p = S.M.Percorso(None,None,dict(cella="c3-replay"))
        p.puro = True
        with self.assertRaisesRegex(ValueError,"visivo dopo"):
            p.genera(dict(dest="c3-replay",condizione="neutra",compito="testo/sistema",
                          png=dict(bianco=[512,608]),limite=3072),None)

    def test_decoder_incompleto_o_sonda_sostituita(self):
        w = {f"language_model.{i}":str(i) for i in range(599)}
        stato = S.M.decoder_firma(w,"a")
        S.M.controlla_decoder(w,"a",stato)
        with self.assertRaises(ValueError):
            S.M.controlla_decoder(w,"b",stato)
        w.pop("language_model.0")
        with self.assertRaises(ValueError):
            S.M.controlla_decoder(w,"a",stato)
