/* Logica della galleria del campione multimodale, senza DOM: regole di confronto (copia di src/limite_vl/mm_correttore.py
 * e della regola delle formule di mm_formule.py, verificata sugli stessi casi), stato della revisione, esportazione e
 * importazione. Il riferimento resta Python: le risposte esportate si possono rivalutare con mm_correttore.valuta. */
(function (root) {
  "use strict";
  var FORMATO = "campione-mm-revisione/1";
  var MENO = "−‒–—―﹣－";
  var TRATTINI = MENO + "‐‑";

  function sostituisciCaratteri(testo, insieme, con) {
    var out = "";
    for (var i = 0; i < testo.length; i++) out += insieme.indexOf(testo[i]) >= 0 ? con : testo[i];
    return out;
  }

  // ------------------------------------------------------------------------------------------- regola delle formule
  var SPAZIATURA = ["\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "\\ ", "~", "\\enspace", "\\thinspace",
    "\\medspace", "\\thickspace", "\\negthinspace", "\\negmedspace", "\\negthickspace"];
  var SPAZIATURA_ARG = ["\\hspace", "\\vspace", "\\phantom", "\\hphantom", "\\vphantom"];
  var STILE = ["\\displaystyle", "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\limits", "\\nolimits"];
  var DIMENSIONE = ["\\left", "\\right", "\\middle", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\Bigl",
    "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr", "\\bigm", "\\Bigm"];
  var FRAZIONI = ["\\frac", "\\dfrac", "\\tfrac", "\\cfrac"];
  var FONT_TRASPARENTI = ["\\mathit", "\\mathnormal"];
  var FONT = {"\\mathrm": "rm", "\\text": "rm", "\\textrm": "rm", "\\textnormal": "rm", "\\mathup": "rm",
    "\\mathbf": "bf", "\\textbf": "bf", "\\boldsymbol": "bf", "\\bm": "bf", "\\mathsf": "sf", "\\textsf": "sf",
    "\\mathtt": "tt", "\\texttt": "tt", "\\mathcal": "cal", "\\mathbb": "bb", "\\mathfrak": "frak"};
  var FUNZIONI = ["sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "lim", "max", "min", "det", "gcd",
    "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan"];
  var SINONIMI = {"\\le": "\\leq", "\\ge": "\\geq", "\\ne": "\\neq", "\\lt": "<", "\\gt": ">", "\\ast": "*",
    "\\lbrace": "\\{", "\\rbrace": "\\}", "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\Vert": "\\|",
    "\\lVert": "\\|", "\\rVert": "\\|", "\\to": "\\rightarrow", "\\gets": "\\leftarrow", "\\dots": "\\ldots",
    "\\dotsc": "\\ldots", "\\dotsb": "\\cdots", "\\land": "\\wedge", "\\lor": "\\vee", "\\lnot": "\\neg",
    "\\colon": ":", "\\centerdot": "\\cdot"};
  var UNICODE = {"−": "-", "‒": "-", "–": "-", "—": "-", "﹣": "-", "－": "-",
    "＋": "+", "＝": "=", "×": "\\times ", "·": "\\cdot ", "⋅": "\\cdot ", "∙": "\\cdot ",
    "≤": "\\leq ", "≥": "\\geq ", "≠": "\\neq ", "±": "\\pm ", "∓": "\\mp ", "÷": "\\div ",
    "′": "'", "″": "''", "∞": "\\infty ", "→": "\\rightarrow ", "α": "\\alpha ",
    "β": "\\beta ", "γ": "\\gamma ", "δ": "\\delta ", "θ": "\\theta ", "λ": "\\lambda ",
    "μ": "\\mu ", "π": "\\pi ", "σ": "\\sigma ", "τ": "\\tau ", "φ": "\\varphi ",
    "ω": "\\omega ", "Δ": "\\Delta ", "Σ": "\\Sigma ", "Ω": "\\Omega "};
  var APICI = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6",
    "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-", "ⁿ": "n", "ⁱ": "i"};
  var PEDICI = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6",
    "₇": "7", "₈": "8", "₉": "9", "₊": "+", "₋": "-", "ₙ": "n", "ᵢ": "i",
    "ₖ": "k"};
  var PRIMO = "\\prime";
  var NEGATI = {"=": "\\neq", "\\in": "\\notin", "<": "\\nless", ">": "\\ngtr"};

  function NonAnalizzabile(msg) { this.message = msg; }

  function spoglia(testo) {
    var t = testo.trim();
    var coppie = [["$$", "$$"], ["\\[", "\\]"], ["\\(", "\\)"], ["$", "$"]];
    for (var i = 0; i < coppie.length; i++) {
      var a = coppie[i][0], b = coppie[i][1];
      if (t.length >= a.length + b.length && t.indexOf(a) === 0 && t.slice(t.length - b.length) === b)
        return t.slice(a.length, t.length - b.length).trim();
    }
    var m = /^\\begin\{(equation\*?|displaymath|math)\}([\s\S]*)\\end\{(equation\*?|displaymath|math)\}$/.exec(t);
    return m && m[1] === m[3] ? m[2].trim() : t;
  }

  function unicodeLatex(testo) {
    var out = "", i = 0;
    while (i < testo.length) {
      var c = testo[i], fatto = false;
      var tabelle = [[APICI, "^"], [PEDICI, "_"]];
      for (var k = 0; k < 2 && !fatto; k++) {
        var tab = tabelle[k][0];
        if (Object.prototype.hasOwnProperty.call(tab, c)) {
          var j = i, s = "";
          while (j < testo.length && Object.prototype.hasOwnProperty.call(tab, testo[j])) { s += tab[testo[j]]; j++; }
          out += tabelle[k][1] + "{" + s + "}";
          i = j;
          fatto = true;
        }
      }
      if (!fatto) {
        out += Object.prototype.hasOwnProperty.call(UNICODE, c) ? UNICODE[c] : c;
        i++;
      }
    }
    return out;
  }

  function token(testo) {
    return unicodeLatex(spoglia(testo)).match(/\\[A-Za-z]+|\\[\s\S]|\S/g) || [];
  }

  function S(t) { return ["sym", t]; }
  function uguali(a, b) { return JSON.stringify(a) === JSON.stringify(b); }
  function tuttiPrimi(seq) { return seq.every(function (n) { return uguali(n, S(PRIMO)); }); }
  function contiene(arr, x) { return arr.indexOf(x) >= 0; }

  function Parser(toks) { this.t = toks; this.i = 0; }
  Parser.prototype.guarda = function () { return this.i < this.t.length ? this.t[this.i] : null; };
  Parser.prototype.prendi = function () {
    if (this.i >= this.t.length) throw new NonAnalizzabile("fine inattesa");
    return this.t[this.i++];
  };
  Parser.prototype.sequenza = function (fine) {
    var items = [];
    for (;;) {
      var t = this.guarda();
      if (t === null) {
        if (fine !== null) throw new NonAnalizzabile("manca " + fine);
        return items;
      }
      if (t === fine) { this.i++; return items; }
      if (t === "}") throw new NonAnalizzabile("} inattesa");
      if (t === "]") { this.i++; items.push(S("]")); continue; }
      if (t === "^" || t === "_") { this.i++; this.indice(items, t, this.argomento()); continue; }
      if (t === "'") { this.i++; this.primo(items); continue; }
      if (t === "&" || t === "\\\\") throw new NonAnalizzabile("allineamento non ammesso");
      Array.prototype.push.apply(items, this.atomo());
    }
  };
  Parser.prototype.argomento = function () {
    var t = this.guarda();
    if (t === null) throw new NonAnalizzabile("argomento mancante");
    if (t === "{") { this.i++; return this.sequenza("}"); }
    if (t === "}" || t === "^" || t === "_" || t === "&") throw new NonAnalizzabile("argomento mancante");
    return this.atomo();
  };
  Parser.prototype.indice = function (items, op, arg) {
    var base = items.length ? items.pop() : ["vuoto"];
    if (base[0] !== "scr") base = ["scr", base, null, null];
    var sup = base[2], sub = base[3];
    if (op === "^") {
      if (sup !== null && !tuttiPrimi(sup)) throw new NonAnalizzabile("doppio apice");
      sup = (sup || []).concat(arg);
    } else {
      if (sub !== null) throw new NonAnalizzabile("doppio pedice");
      sub = arg;
    }
    items.push(["scr", base[1], sup, sub]);
  };
  Parser.prototype.primo = function (items) {
    var base = items.length ? items.pop() : ["vuoto"];
    if (base[0] !== "scr") base = ["scr", base, null, null];
    if (base[2] !== null && !tuttiPrimi(base[2])) throw new NonAnalizzabile("primo dopo un apice");
    items.push(["scr", base[1], (base[2] || []).concat([S(PRIMO)]), base[3]]);
  };
  Parser.prototype.atomo = function () {
    var t = this.prendi();
    if (t === "{") return this.sequenza("}");
    if (contiene(SPAZIATURA, t) || contiene(STILE, t)) return [];
    if (contiene(SPAZIATURA_ARG, t)) { this.argomento(); return []; }
    if (contiene(DIMENSIONE, t)) {
      var d = this.prendi();
      if (d === "{" || d === "}") throw new NonAnalizzabile("delimitatore mancante");
      return d === "." ? [] : [S(SINONIMI[d] || d)];
    }
    if (contiene(FRAZIONI, t)) {
      var num = this.argomento();
      var den = this.argomento();
      return [["frac", num, den]];
    }
    if (t === "\\sqrt") {
      var idx = null;
      if (this.guarda() === "[") { this.i++; idx = this.sequenza("]"); }
      return [["sqrt", idx, this.argomento()]];
    }
    if (contiene(FONT_TRASPARENTI, t)) return this.argomento();
    if (Object.prototype.hasOwnProperty.call(FONT, t) || t === "\\operatorname") {
      var arg = this.argomento();
      var lettere = arg.every(function (n) { return n[0] === "sym" && n[1].length === 1 && /[A-Za-z]/.test(n[1]); });
      var parola = arg.map(function (n) { return n[0] === "sym" ? n[1] : ""; }).join("");
      if (lettere && contiene(FUNZIONI, parola) && contiene(["\\operatorname", "\\mathrm", "\\text", "\\textrm"], t))
        return [S("\\" + parola)];
      if (t === "\\operatorname") return [["font", "op", arg]];
      var dritti = arg.every(function (n) { return n[0] === "sym" && !/^[A-Za-z]/.test(n[1]) && n[1][0] !== "\\"; });
      if (dritti) return arg;
      return [["font", FONT[t], arg]];
    }
    if (t === "\\not") {
      var dd = this.prendi();
      return [S(NEGATI[dd] || ("\\not" + dd))];
    }
    if (t === "^" || t === "_" || t === "}") throw new NonAnalizzabile(t + " inatteso");
    return [S(SINONIMI[t] || t)];
  };

  function analizza(testo) {
    var p = new Parser(token(testo));
    var seq = p.sequenza(null);
    if (!seq.length) throw new NonAnalizzabile("trascrizione vuota");
    return seq;
  }

  function provaAnalisi(testo) {
    if (testo === null || testo === undefined) return null;
    try { return analizza(testo); } catch (e) { if (e instanceof NonAnalizzabile) return null; throw e; }
  }

  function stessaScrittura(a, b) {
    var ta = provaAnalisi(a), tb = provaAnalisi(b);
    return ta !== null && tb !== null && uguali(ta, tb);
  }

  // ------------------------------------------------------------------------------------------- risposta finale
  function boxed(testo) {
    var start = testo.lastIndexOf("\\boxed{");
    if (start < 0) return {contenuto: null, chiuso: true};
    var i = start + 7, depth = 1;
    for (var j = i; j < testo.length; j++) {
      if (testo[j] === "{") depth++;
      else if (testo[j] === "}") depth--;
      if (depth === 0) return {contenuto: testo.slice(i, j), chiuso: true};
    }
    return {contenuto: null, chiuso: false};
  }

  function svolgiLatex(testo) {
    var prima = null;
    while (prima !== testo) {
      prima = testo;
      testo = testo.replace(/\\(?:text|textbf|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}/g, "$1");
    }
    testo = testo.replace(/\\(?:left|right)(?![A-Za-z])/g, "");
    return testo.split("$").join("").split("\\,").join(" ").split("\\!").join("").split("\\ ").join(" ");
  }

  function finale(testo) {
    testo = sostituisciCaratteri(testo, MENO, "-");
    var k = testo.lastIndexOf("</think>");
    if (k >= 0) testo = testo.slice(k + 8);
    if (testo.indexOf("<think>") >= 0) return {risposta: null, motivo: "ragionamento non chiuso"};
    var b = boxed(testo);
    if (!b.chiuso) return {risposta: null, motivo: "\\boxed non chiuso"};
    if (b.contenuto !== null) testo = b.contenuto;
    var righe = svolgiLatex(testo).split(/\r?\n/).map(function (r) { return r.trim(); })
      .filter(function (r) { return r.length > 0; });
    if (!righe.length) return {risposta: "", motivo: ""};
    var r = righe[0].trim().replace(/^[`"'“”‘’]+|[`"'“”‘’]+$/g, "").trim();
    return {risposta: r.replace(/[.!;:]+$/, "").trim(), motivo: ""};
  }

  function finaleFormula(testo) {
    var k = testo.lastIndexOf("</think>");
    if (k >= 0) testo = testo.slice(k + 8);
    if (testo.indexOf("<think>") >= 0) return {risposta: null, motivo: "ragionamento non chiuso"};
    var b = boxed(testo);
    if (!b.chiuso) return {risposta: null, motivo: "\\boxed non chiuso"};
    if (b.contenuto !== null) testo = b.contenuto;
    var righe = testo.split(/\r?\n/).map(function (r) { return r.trim(); }).filter(function (r) { return r.length; });
    if (!righe.length) return {risposta: "", motivo: ""};
    var r = righe[0].replace(/^`+|`+$/g, "").trim();
    if (r.slice(-1) === ".") r = r.slice(0, -1).trim();
    return {risposta: r, motivo: ""};
  }

  // ------------------------------------------------------------------------------------------- altre regole
  var UNITA_EQUIVALENTI = {"l": "L", "ml": "mL", "ºC": "°C", "° C": "°C", "deg C": "°C",
    "percent": "%"};

  function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  function decimale(s) {
    var m = /^([-+]?)(\d+)(?:\.(\d+))?$/.exec(s);
    if (!m) return null;
    var intero = m[2].replace(/^0+(?=\d)/, ""), frazione = (m[3] || "").replace(/0+$/, "");
    var segno = m[1] === "-" && (intero !== "0" || frazione) ? "-" : "";
    return segno + intero + (frazione ? "." + frazione : "");
  }

  function virgole(testo) {
    return testo.replace(/(\d),(?=\d{3}(?!\d))/g, "$1").replace(/(\d),(?=\d)/g, "$1.");
  }

  function togliNomi(testo, nomi) {
    (nomi || []).slice().sort(function (a, b) { return b.length - a.length; }).forEach(function (n) {
      testo = testo.replace(new RegExp("(?<![\\w])" + escapeRe(n) + "(?![\\w])", "gi"), " ");
    });
    return testo;
  }

  function normTesto(s) {
    return sostituisciCaratteri(s.normalize("NFKC"), TRATTINI, "-").split(/\s+/).filter(Boolean).join(" ").toLowerCase();
  }

  function valuta(tipo, risposta, gold, opzioni, contesto) {
    if (risposta === null || risposta === undefined) return {esito: "non interpretabile", letta: null, motivo: "risposta mancante"};
    var f, r;
    if (tipo === "formula") {
      f = finaleFormula(risposta);
      if (f.risposta === null) return {esito: "non interpretabile", letta: null, motivo: f.motivo};
      if (provaAnalisi(f.risposta) === null)
        return {esito: "non interpretabile", letta: f.risposta, motivo: "trascrizione non analizzabile"};
      return {esito: stessaScrittura(f.risposta, gold) ? "corretto" : "errato", letta: f.risposta, motivo: ""};
    }
    f = finale(risposta);
    if (f.risposta === null) return {esito: "non interpretabile", letta: null, motivo: f.motivo};
    r = sostituisciCaratteri(f.risposta.normalize("NFKC"), TRATTINI, "-");
    if (tipo === "numero") {
      var testo = virgole(togliNomi(r, contesto));
      var trovati = testo.match(/(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\d)/g) || [];
      var valori = {};
      trovati.forEach(function (x) { var d = decimale(x); if (d !== null) valori[d] = true; });
      var chiavi = Object.keys(valori);
      if (!chiavi.length) return {esito: "non interpretabile", letta: r, motivo: "nessun numero"};
      if (chiavi.length > 1) return {esito: "contraddittoria", letta: r, motivo: "più numeri diversi"};
      return {esito: chiavi[0] === decimale(gold) ? "corretto" : "errato", letta: chiavi[0], motivo: ""};
    }
    if (tipo === "nome") {
      var nominati = (opzioni || []).filter(function (o) {
        return new RegExp("(?<![\\w])" + escapeRe(o) + "(?![\\w])", "i").test(r);
      });
      if (!nominati.length) return {esito: "non interpretabile", letta: r, motivo: "nessuna opzione nominata"};
      var distinti = {};
      nominati.forEach(function (o) { distinti[o.toLowerCase()] = true; });
      if (Object.keys(distinti).length > 1) return {esito: "contraddittoria", letta: r, motivo: "più opzioni nominate"};
      return {esito: nominati[0].toLowerCase() === gold.toLowerCase() ? "corretto" : "errato", letta: nominati[0], motivo: ""};
    }
    if (tipo === "valore_unita") {
      var re = /^\s*([-+]?\d+(?:[.,]\d+)?)\s*(.*?)\s*$/;
      var m = re.exec(virgole(r)), g = re.exec(gold);
      if (!m || !m[2]) return {esito: "non interpretabile", letta: r, motivo: "manca il valore o l'unità"};
      var ur = UNITA_EQUIVALENTI[m[2]] || m[2], ug = UNITA_EQUIVALENTI[g[2]] || g[2];
      var ok = decimale(m[1].replace(",", ".")) === decimale(g[1]) && ur === ug;
      return {esito: ok ? "corretto" : "errato", letta: m[1] + " " + ur, motivo: ""};
    }
    if (tipo === "testo") return {esito: normTesto(r) === normTesto(gold) ? "corretto" : "errato", letta: r, motivo: ""};
    throw new Error("tipo di risposta sconosciuto: " + tipo);
  }

  // ------------------------------------------------------------------------------------------- stato della revisione
  var SEGNI = ["ambiguo", "gold_errato", "illeggibile"];

  function nuovoStato(meta, adesso) {
    return {formato: FORMATO, pacchetto: meta.pacchetto, commit: meta.commit, creato: adesso, voci: {}};
  }

  function voce(stato, id) {
    if (!stato.voci[id]) stato.voci[id] = {risposta: null, non_so: false, salvata: null, gold_visto: null,
      modificata_dopo_gold: 0, segni: {}, nota: "", segnata: null};
    return stato.voci[id];
  }

  /* Salva la prima risposta e mostra il gold; una modifica successiva si conta e la prima resta. */
  function salvaRisposta(stato, id, risposta, nonSo, adesso) {
    var v = voce(stato, id);
    risposta = (risposta || "").trim();
    if (!nonSo && !risposta) return {ok: false, motivo: "Scrivi una risposta o segna «non so»."};
    if (v.gold_visto === null) {
      v.risposta = nonSo ? null : risposta;
      v.non_so = !!nonSo;
      v.salvata = adesso;
      v.gold_visto = adesso;
    } else if ((nonSo ? null : risposta) !== v.risposta) {
      v.modificata_dopo_gold += 1;
      v.risposta_dopo_gold = nonSo ? null : risposta;
    }
    return {ok: true};
  }

  function segna(stato, id, segni, nota, adesso) {
    var v = voce(stato, id);
    v.segni = {};
    SEGNI.forEach(function (s) { if (segni[s]) v.segni[s] = true; });
    v.nota = (nota || "").trim();
    v.segnata = adesso;
    v.segnata_prima_del_gold = v.gold_visto === null;
  }

  function esitoVoce(stato, id, soluzione) {
    var v = stato.voci[id];
    if (!v || v.gold_visto === null) return null;
    if (v.non_so) return {esito: "non so", letta: null, motivo: ""};
    return valuta(soluzione.tipo_risposta, v.risposta, soluzione.gold, soluzione.opzioni, soluzione.contesto);
  }

  function conteggi(stato, esempi, soluzioni) {
    var out = {totale: esempi.length, risposte: 0, corrette: 0, non_so: 0, segnalati: 0, per_famiglia: {}};
    esempi.forEach(function (e) {
      var f = out.per_famiglia[e.famiglia] || (out.per_famiglia[e.famiglia] = {totale: 0, risposte: 0, corrette: 0});
      f.totale++;
      var v = stato.voci[e.id];
      if (v && Object.keys(v.segni || {}).length) out.segnalati++;
      if (!v || v.gold_visto === null) return;
      out.risposte++; f.risposte++;
      if (v.non_so) { out.non_so++; return; }
      if (esitoVoce(stato, e.id, soluzioni[e.id]).esito === "corretto") { out.corrette++; f.corrette++; }
    });
    return out;
  }

  function segnalati(stato) {
    return Object.keys(stato.voci).filter(function (id) { return Object.keys(stato.voci[id].segni || {}).length; }).sort();
  }

  function esporta(stato, esempi, soluzioni) {
    var righe = esempi.map(function (e) {
      var v = stato.voci[e.id] || null, s = soluzioni[e.id], es = esitoVoce(stato, e.id, s);
      return {id: e.id, famiglia: e.famiglia, split: s.split, condizione: s.condizione, compito: s.compito,
        risposta: v ? v.risposta : null, non_so: v ? v.non_so : false, esito_regola: es ? es.esito : null,
        gold: v && v.gold_visto !== null ? s.gold : null, segni: v ? Object.keys(v.segni || {}) : [],
        nota: v ? v.nota : "", modificata_dopo_gold: v ? v.modificata_dopo_gold : 0};
    });
    return JSON.stringify({formato: FORMATO, pacchetto: stato.pacchetto, commit: stato.commit, stato: stato,
      righe: righe}, null, 1);
  }

  function tsv(stato, esempi, soluzioni) {
    var pulisci = function (x) { return String(x === null || x === undefined ? "" : x).replace(/[\t\r\n]+/g, " "); };
    var testa = ["id", "famiglia", "split", "condizione", "compito", "risposta", "non_so", "esito_regola", "segni", "nota"];
    var righe = JSON.parse(esporta(stato, esempi, soluzioni)).righe.map(function (r) {
      return [r.id, r.famiglia, r.split, r.condizione, r.compito, r.risposta, r.non_so ? "sì" : "", r.esito_regola,
        r.segni.join(","), r.nota].map(pulisci).join("\t");
    });
    return [testa.join("\t")].concat(righe).join("\n") + "\n";
  }

  function importa(testo, meta) {
    var dati = JSON.parse(testo);
    var stato = dati.stato || dati;
    if (stato.formato !== FORMATO) throw new Error("formato " + stato.formato + " invece di " + FORMATO);
    if (stato.pacchetto !== meta.pacchetto) throw new Error("pacchetto " + stato.pacchetto + " invece di " + meta.pacchetto);
    return stato;
  }

  root.CampioneLogica = {FORMATO: FORMATO, SEGNI: SEGNI, valuta: valuta, stessaScrittura: stessaScrittura,
    analizza: analizza, provaAnalisi: provaAnalisi, finale: finale, finaleFormula: finaleFormula,
    nuovoStato: nuovoStato, voce: voce, salvaRisposta: salvaRisposta, segna: segna, esitoVoce: esitoVoce,
    conteggi: conteggi, segnalati: segnalati, esporta: esporta, tsv: tsv, importa: importa};
})(this);
