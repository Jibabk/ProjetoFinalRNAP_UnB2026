"""Utilitários de configuração e download verificado por hash."""
from __future__ import annotations

import datetime
import hashlib
import os
import subprocess
import urllib.request
from pathlib import Path

import yaml

# Raiz do repositório: src/terrafm_temporal/utils.py -> parents[2].
REPO_ROOT = Path(__file__).resolve().parents[2]

_CHUNK = 1024 * 1024  # 1 MiB


def repo_path(p: str | Path) -> Path:
    """Caminho relativo vira relativo à raiz do repositório; absoluto fica inalterado."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path) -> dict:
    """Lê um YAML (caminho relativo à raiz do repositório) com ``yaml.safe_load``."""
    with open(repo_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    """SHA-256 em hexadecimal, lido em blocos de 1 MiB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, sha256: str) -> Path:
    """Baixa ``url`` para ``dest`` verificando o SHA-256; idempotente.

    Se ``dest`` já existe e o hash confere, não acessa a URL. Caso contrário,
    grava em ``dest.name + ".part"`` e só move para ``dest`` se o hash conferir.
    """
    dest = Path(dest)
    if dest.exists() and sha256_file(dest) == sha256:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as resp, open(part, "wb") as f:
        while chunk := resp.read(_CHUNK):
            f.write(chunk)
            h.update(chunk)

    got = h.hexdigest()
    if got != sha256:
        part.unlink()
        raise ValueError(f"sha256 mismatch for {url}: expected {sha256}, got {got}")
    os.replace(part, dest)
    return dest


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def git_info() -> dict:
    """``{"git_commit": <git rev-parse HEAD>, "git_dirty": <há mudanças não commitadas>}``."""
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain"))}


def env_info() -> dict:
    """Máquina da rodada: ``torch_version`` (build, ex. ``2.14.1+cu130``), ``gpu`` (None sem CUDA) e ``os``."""
    import platform

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    # str(): torch.__version__ é TorchVersion, que o yaml.safe_dump não representa
    return {"torch_version": str(torch.__version__), "gpu": gpu, "os": platform.system()}


def make_run_dir(runs_dir: Path, name: str, config: dict, seed: int) -> Path:
    """Cria ``<runs_dir>/<AAAAMMDD-HHMM>_<name>/`` e grava ``config.yaml``.

    O arquivo traz ``config`` mais ``seed``, ``git_commit`` (``git rev-parse HEAD``), ``git_dirty``
    (há mudanças não commitadas) e a máquina (``env_info``: ``torch_version``, ``gpu``, ``os``).
    Uma pasta que já existe levanta ``FileExistsError``.
    """
    run_dir = Path(runs_dir) / f"{datetime.datetime.now():%Y%m%d-%H%M}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    info = {"seed": seed, **git_info(), **env_info()}
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**config, **info}, f, sort_keys=False, allow_unicode=True)
    return run_dir
