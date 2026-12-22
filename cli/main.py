# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

CLI_DIR = Path(__file__).parent.resolve()
# Add the current directory to sys.path so we can import spinalml_cli
sys.path.insert(0, str(CLI_DIR))

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _detect_os_arch() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        return "windows-x64"
    if system == "linux":
        if "arm" in machine or "aarch64" in machine:
            return "linux-arm64"
        return "linux-x64"
    if system == "darwin":
        if "arm" in machine or "aarch64" in machine:
            return "darwin-arm64"
        return "darwin-x64"
    raise RuntimeError(f"Unsupported OS/Arch: {system}/{machine}")


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _has_cli_packages(venv_dir: Path) -> bool:
    if os.name == "nt":
        site_dir = venv_dir / "Lib" / "site-packages"
    else:
        candidates = list((venv_dir / "lib").glob("python*/site-packages"))
        site_dir = candidates[0] if candidates else Path("")
    if not site_dir or not site_dir.is_dir():
        return False
    return all((site_dir / pkg).exists() for pkg in ("typer", "rich", "requests"))


def _download_with_ua(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) spinalml-cli")]
    with opener.open(url) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def _install_uv_stdlib(tools_dir: Path, config: dict) -> Path:
    is_win = os.name == "nt"
    uv_bin = tools_dir / ("uv.exe" if is_win else "uv")
    if uv_bin.exists():
        return uv_bin

    os_arch = _detect_os_arch()
    url = config["tools"]["uv"][os_arch]
    print(f"[spinalml] Bootstrapping uv into {tools_dir}...")
    archive_path = tools_dir / ("uv-download.zip" if is_win else "uv-download.tar.gz")
    extract_dir = tools_dir / ".uv-extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)

    _download_with_ua(url, archive_path)
    if is_win:
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_dir)

    for name in ("uv", "uvx"):
        src = next(extract_dir.rglob(f"{name}.exe" if is_win else name), None)
        if src is None or not src.is_file():
            continue
        dest = tools_dir / (f"{name}.exe" if is_win else name)
        if dest.exists():
            dest.unlink()
        shutil.move(str(src), str(dest))
        if not is_win:
            dest.chmod(0o755)

    archive_path.unlink(missing_ok=True)
    shutil.rmtree(extract_dir, ignore_errors=True)
    if not uv_bin.exists():
        raise RuntimeError(f"Failed to install uv at {uv_bin}")

    manifest_path = tools_dir / ".installed_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}
    manifest["uv"] = url
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return uv_bin


def _ensure_cli_venv_and_reexec() -> None:
    if getattr(sys, "frozen", False):
        return

    tools_dir = Path.home() / ".spinalml_tools"
    venv_dir = tools_dir / ".venv"
    venv_py = _venv_python(venv_dir)

    try:
        in_managed_venv = Path(sys.prefix).resolve() == venv_dir.resolve()
    except Exception:
        in_managed_venv = False

    if in_managed_venv or os.environ.get("_SPINALML_BOOTSTRAPPED") == "1":
        return

    if not venv_py.exists() or not _has_cli_packages(venv_dir):
        tools_dir.mkdir(parents=True, exist_ok=True)
        config = json.loads((CLI_DIR / "config.json").read_text(encoding="utf-8"))
        uv_bin = _install_uv_stdlib(tools_dir, config)
        if not venv_py.exists():
            print(f"[spinalml] Creating unified Python 3.12 environment at {venv_dir}...")
            subprocess.run([str(uv_bin), "venv", "-p", "3.12", str(venv_dir)], check=True)
        cli_pkgs = config.get("python_packages", {}).get(
            "cli", ["typer>=0.9.0", "requests>=2.31.0", "rich>=13.0.0"]
        )
        print("[spinalml] Installing minimal CLI dependencies...")
        subprocess.run(
            [str(uv_bin), "pip", "install", "--python", str(venv_py), *cli_pkgs],
            check=True,
        )

    env = os.environ.copy()
    env["_SPINALML_BOOTSTRAPPED"] = "1"
    raise SystemExit(
        subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    )


_ensure_cli_venv_and_reexec()

from spinalml_cli.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
