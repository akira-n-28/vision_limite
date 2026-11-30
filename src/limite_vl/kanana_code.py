"""Codice di Kanana-2 Vision Encoder (tiny e medium) dagli snapshot fissati nella cache Hugging Face del progetto.

Niente trust_remote_code. I due repository hanno gli stessi tre file Python e lo stesso preprocessor_config.json; qui si
importano come pacchetto `kanana2_ve` solo se lo SHA-256 di ogni file coincide con quello fissato sotto. Lo stesso
pacchetto serve tiny e medium (un solo percorso): li distinguono solo config.json e i pesi. I file restano nella cache
HF, sotto la Kanana Open License, e non si copiano nel repository.

Scaricati col kit (gruppo pilota1-encoder di downloads/sources.tsv, solo codice e configurazioni). Questo modulo usa solo
la libreria standard finché non si chiama load().
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path

REVISIONS = {
    "kakaocorp/kanana-2-vision-encoder-medium": "f97bf1d13da09f46f3afc7374ebedf86e17bd6e1",
    "kakaocorp/kanana-2-vision-encoder-tiny": "df5f3b7752af77d2cccdaea78aac1a5aa3344e58",
}
MODEL_TYPE = "kanana2_vision_encoder"
PACKAGE = "kanana2_ve"
# File uguali nei due snapshot (gitsha1 del manifest controllato al download del 2026-11-30).
PINNED_SHA256 = {
    "configuration_kanana2_ve.py": "22143854a4ba927d9b28dbcd271154e8a5508147e25de44d03f4f4d43d43c20a",
    "image_processing_kanana2_ve.py": "f0d3a19ea4357e1c1e947f20d64e81b0b92029b24d4959ba93e954ddaf722407",
    "modeling_kanana2_ve.py": "3d70d91d0e643de50eb4bd673f7be52d3c4e27bcd76efbb3a5e2f3604efff2b6",
    "preprocessor_config.json": "9666d721a23526cccc843e4d6ec394cd4fb215354413034256ddeafc63f359d9",
}
# config.json, l'unico file diverso fra i due modelli oltre ai pesi.
CONFIG_SHA256 = {
    "kakaocorp/kanana-2-vision-encoder-medium": "ef05779338da04d62902a79d9e3c67cd6db3f83cc1354eaa9f85ab4e75946b81",
    "kakaocorp/kanana-2-vision-encoder-tiny": "e41b33b7029052d1cf0ad90f55198fe90613df8952aaeb03475f4f1831c1fefa",
}
# model.safetensors (file LFS: il blob nella cache HF ha per nome lo sha256), dal manifest del gruppo pilota1-encoder-pesi.
WEIGHTS_SHA256 = {
    "kakaocorp/kanana-2-vision-encoder-medium": "9bb9a510d421ca7ecc08afc5fad2a151d71e249ea81ee70901015e1a3b505359",
    "kakaocorp/kanana-2-vision-encoder-tiny": "92c1631f14756cc1006071726fa45ced973513cad1579c23672add239f7a712d",
}


def snapshot(repo: str, hf_home: str | None = None) -> Path:
    """$HF_HOME/hub/models--<org>--<nome>/snapshots/<revisione fissata>."""
    home = hf_home or os.environ.get("HF_HOME")
    if not home:
        raise RuntimeError("HF_HOME non impostata (source config/paths.env)")
    return Path(home) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / REVISIONS[repo]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(directory: Path | str) -> str:
    """Controlla i file comuni e config.json dello snapshot; restituisce il repository riconosciuto da config.json."""
    directory = Path(directory)
    errors = []
    for name, expected in PINNED_SHA256.items():
        path = directory / name
        if not path.is_file():
            errors.append(f"{path}: assente (downloads/build_manifests.sh pilota1-encoder)")
        elif (actual := sha256(path)) != expected:
            errors.append(f"{path}: sha256 {actual[:12]}, atteso {expected[:12]}")
    config = directory / "config.json"
    digest = sha256(config) if config.is_file() else None
    repo = next((r for r, h in CONFIG_SHA256.items() if h == digest), None)
    if repo is None:
        errors.append(f"{config}: sha256 {digest and digest[:12]}, non è il config.json di tiny né di medium")
    if errors:
        raise RuntimeError("codice di Kanana-2 non verificato:\n" + "\n".join(errors))
    return repo


def load(directory: Path | str) -> types.ModuleType:
    """modeling_kanana2_ve del pacchetto `kanana2_ve`, importato da `directory` dopo verify(). Se il pacchetto è già stato
    importato da un altro snapshot lo si riusa: i file hanno gli stessi SHA-256."""
    verify(directory)
    name = f"{PACKAGE}.modeling_kanana2_ve"
    if name in sys.modules:
        return sys.modules[name]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(directory)]
    sys.modules[PACKAGE] = package
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # niente __pycache__ dentro la cache HF
    try:
        importlib.import_module(f"{PACKAGE}.image_processing_kanana2_ve")
        return importlib.import_module(name)
    finally:
        sys.dont_write_bytecode = write_bytecode


def preprocessor_config(directory: Path | str) -> dict:
    config = json.loads((Path(directory) / "preprocessor_config.json").read_text())
    config.pop("auto_map", None)
    return config


def image_processor(directory: Path | str):
    """Il processore ufficiale (Kanana2VisionEncoderImageProcessor) con il preprocessor_config.json dello snapshot."""
    load(directory)
    module = sys.modules[f"{PACKAGE}.image_processing_kanana2_ve"]
    return module.Kanana2VisionEncoderImageProcessor(**preprocessor_config(directory))
