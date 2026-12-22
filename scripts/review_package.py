"""Lettura e controlli dei pacchetti JavaScript di revisione (MAVIS)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from limite_vl.provenance import sha256_text


class Failed(Exception):
    pass


def js_text(var: str, obj) -> str:
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return f"window.{var} = " + text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + ";\n"


def read_js(path: Path, var: str):
    text = path.read_text(encoding="utf-8")
    head = f"window.{var} = "
    if not text.startswith(head) or not text.endswith(";\n"):
        raise Failed(f"{path}: non è un file window.{var} = ...;")
    return json.loads(text[len(head):-2])


def canonical_digest(obj) -> str:
    return sha256_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


REGEX_BEFORE = set("(,=:[!&|?{};+-*%<>~^") | {"", "return", "typeof"}


def js_lexical(text: str) -> str | None:
    """Controllo lessicale minimo di un file JavaScript: commenti e stringhe chiusi, espressioni regolari riconosciute
    dal token precedente, parentesi tonde, quadre e graffe bilanciate. Non è un parser e non esegue il codice: un errore
    di sintassi d'altro tipo (una virgola mancante) non si vede. Restituisce il primo problema o None."""
    pairs, stack, i, n, prev = {")": "(", "]": "[", "}": "{"}, [], 0, len(text), ""

    def where(k: int) -> str:
        return f"riga {text.count(chr(10), 0, k) + 1}"

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                return f"commento non chiuso ({where(i)})"
            i = j + 2
        elif ch in "\"'`":
            j = i + 1
            while j < n and text[j] != ch:
                if text[j] == "\\":
                    j += 1
                elif text[j] == "\n" and ch != "`":
                    return f"stringa non chiusa ({where(i)})"
                j += 1
            if j >= n:
                return f"stringa non chiusa ({where(i)})"
            i, prev = j + 1, "stringa"
        elif ch == "/" and prev in REGEX_BEFORE:
            j, in_class = i + 1, False
            while j < n:
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "\n":
                    return f"espressione regolare non chiusa ({where(i)})"
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    break
                j += 1
            i = j + 1
            while i < n and text[i].isalpha():
                i += 1
            prev = "regex"
        elif ch in "([{":
            stack.append((ch, i))
            i, prev = i + 1, ch
        elif ch in ")]}":
            if not stack or stack[-1][0] != pairs[ch]:
                return f"{ch} non atteso ({where(i)})"
            stack.pop()
            i, prev = i + 1, ch
        elif ch.isalnum() or ch in "_$":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            i, prev = j, text[i:j]
        else:
            i, prev = i + 1, ch
    return f"{stack[-1][0]} non chiuso ({where(stack[-1][1])})" if stack else None


DUKTAPE = "/lib/x86_64-linux-gnu/libduktape.so.207"  # libreria di sistema di lagrange0 (Duktape 2.7, ES5.1)


class JSError(Exception):
    pass


class Duktape:
    """Motore JavaScript Duktape caricato con ctypes. Ogni sorgente si valuta con l'eval globale del motore (eval
    indiretto: ambito globale, come uno <script>), chiamato in modo protetto: un errore JavaScript diventa JSError con
    il messaggio e la riga, senza fermare l'interprete."""

    def __init__(self, path: str):
        import ctypes
        self.c = ctypes
        lib = ctypes.CDLL(path)
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        lib.duk_create_heap.restype, lib.duk_create_heap.argtypes = vp, [vp] * 5
        lib.duk_destroy_heap.restype, lib.duk_destroy_heap.argtypes = None, [vp]
        lib.duk_get_global_string.restype, lib.duk_get_global_string.argtypes = ctypes.c_uint, [vp, ctypes.c_char_p]
        lib.duk_push_lstring.restype, lib.duk_push_lstring.argtypes = vp, [vp, ctypes.c_char_p, sz]
        lib.duk_pcall.restype, lib.duk_pcall.argtypes = ctypes.c_int, [vp, ctypes.c_int]
        lib.duk_safe_to_lstring.restype = vp
        lib.duk_safe_to_lstring.argtypes = [vp, ctypes.c_int, ctypes.POINTER(sz)]
        lib.duk_pop.restype, lib.duk_pop.argtypes = None, [vp]
        lib.duk_get_top.restype, lib.duk_get_top.argtypes = ctypes.c_int, [vp]
        self.lib, self.ctx = lib, lib.duk_create_heap(None, None, None, None, None)
        if not self.ctx:
            raise Failed(f"{path}: heap di Duktape non creato")

    def eval(self, source: str, name: str = "codice") -> str:
        lib, ctx, c = self.lib, self.ctx, self.c
        top = lib.duk_get_top(ctx)
        lib.duk_get_global_string(ctx, b"eval")
        data = source.encode("utf-8")
        lib.duk_push_lstring(ctx, data, len(data))
        rc = lib.duk_pcall(ctx, 1)
        n = c.c_size_t()
        ptr = lib.duk_safe_to_lstring(ctx, -1, c.byref(n))
        text = c.string_at(ptr, n.value).decode("utf-8", "replace") if ptr else ""
        lib.duk_pop(ctx)
        if lib.duk_get_top(ctx) != top:
            raise Failed(f"{name}: pila di Duktape non bilanciata")
        if rc != 0:
            raise JSError(f"{name}: {text}")
        return text

    def close(self) -> None:
        self.lib.duk_destroy_heap(self.ctx)


WORD = re.compile(r"[A-Za-z0-9_]")


def bounded(text: str, s: str) -> bool:
    """s compare in text come parola intera, o con bordi non alfanumerici (come confinato() in test.js)."""
    i = text.find(s)
    while i >= 0:
        before = text[i - 1] if i else " "
        after = text[i + len(s)] if i + len(s) < len(text) else " "
        if ((not WORD.match(s[0]) or not WORD.match(before))
                and (not WORD.match(s[-1]) or not WORD.match(after))):
            return True
        i = text.find(s, i + 1)
    return False
