# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

import os
import tarfile
import urllib.request
import sys
import subprocess
import json
from pathlib import Path

from .config import TOOLS_DIR, get_bin_path

MANIFEST_FILE = TOOLS_DIR / ".installed_manifest.json"

def _load_manifest() -> dict:
    if MANIFEST_FILE.exists():
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_manifest(manifest: dict):
    try:
        with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    except Exception:
        pass

def clean_coursier_cache(console=None, debug: bool = False):
    """Removes cached Coursier / Ivy artifacts to avoid SHA-1 checksum corruption."""
    import shutil
    home = Path.home()
    dirs = [
        home / ".cache" / "coursier",
        home / ".coursier",
        home / ".ivy2" / "cache"
    ]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        dirs.append(Path(local_app_data) / "Coursier" / "Cache")
    app_data = os.environ.get("APPDATA")
    if app_data:
        dirs.append(Path(app_data) / "Coursier")

    cleaned = False
    for d in dirs:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            cleaned = True
    if cleaned:
        msg = "Cleared Coursier & Ivy cache to prevent checksum corruption."
        if debug:
            print(msg)
        elif console:
            console.print(f"[dim cyan]{msg}[/dim cyan]")

def is_initial_setup_complete() -> bool:
    """Fast filesystem check (< 1 ms) for base tools + unified Python env."""
    is_win = os.name == "nt"
    if not (TOOLS_DIR / "oss-cad-suite").is_dir():
        return False
    if not (TOOLS_DIR / ("mill.bat" if is_win else "mill")).exists():
        return False
    if not (TOOLS_DIR / ("uv.exe" if is_win else "uv")).exists():
        return False
    if is_win and not (TOOLS_DIR / "w64devkit").is_dir():
        return False
    from .pyenv import venv_python
    py = venv_python(TOOLS_DIR / ".venv")
    if not py.exists():
        return False
    manifest = _load_manifest()
    return bool(manifest.get("base_env"))


def ensure_uv(debug: bool = False) -> None:
    """Downloads only the managed uv/uvx binaries if missing (avoids full FPGA toolchain setup)."""
    is_win = os.name == "nt"
    if (TOOLS_DIR / ("uv.exe" if is_win else "uv")).exists():
        return
    from .config import get_uv_url, load_config
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    if debug:
        install_uv(get_uv_url(load_config()), debug=True)
    else:
        from rich.console import Console
        c = Console()
        c.print("[bold cyan]uv not found: installing managed uv/uvx...[/bold cyan]")
        install_uv(get_uv_url(load_config()), debug=False, console=c)


def ensure_initial_setup(debug: bool = False) -> None:
    """Automatically runs initial setup if base toolchain or Python env is missing."""
    if is_initial_setup_complete():
        return
    from .config import load_config
    if not debug:
        try:
            from rich.console import Console
            Console().print("[bold cyan]First-time setup: provisioning SpinalML toolchain & Python env...[/bold cyan]")
        except Exception:
            print("First-time setup: provisioning SpinalML toolchain & Python env...")
    setup_tools(load_config(), debug=debug)


def setup_tools(config: dict, debug: bool = False, force: bool = False, clean_cache: bool = False):
    from .config import get_oss_cad_suite_url, get_mill_url, get_w64devkit_url, get_uv_url, get_os_arch, get_active_framework_root
    from .pyenv import ensure_managed_env, print_doctor
    
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    get_active_framework_root()
    
    if force or clean_cache:

        clean_coursier_cache(debug=debug)

    is_win = "windows" in get_os_arch()
    
    if debug:
        print(f"Setting up tools in {TOOLS_DIR}...")
        install_oss_cad_suite(get_oss_cad_suite_url(config), debug=True, force=force)
        if is_win:
            install_w64devkit(get_w64devkit_url(config), debug=True, force=force)
        install_mill(get_mill_url(config), debug=True, force=force)
        install_uv(get_uv_url(config), debug=True, force=force)
        ensure_managed_env(debug=True, force=force, config=config)
        manifest = _load_manifest()
        manifest["base_env"] = True
        _save_manifest(manifest)
        print_doctor(debug=True)
        print("Setup completed successfully!")
    else:
        from rich.console import Console
        console = Console()
        console.print(f"[bold blue]Checking tools in {TOOLS_DIR}...[/bold blue]")
        try:
            install_oss_cad_suite(get_oss_cad_suite_url(config), debug=False, console=console, force=force)
            if is_win:
                install_w64devkit(get_w64devkit_url(config), debug=False, console=console, force=force)
            install_mill(get_mill_url(config), debug=False, console=console, force=force)
            install_uv(get_uv_url(config), debug=False, console=console, force=force)
            ensure_managed_env(console=console, force=force, config=config)
            manifest = _load_manifest()
            manifest["base_env"] = True
            _save_manifest(manifest)
            envs_ok = print_doctor(console=console)
            if envs_ok:
                console.print("[bold green]Tools are verified and up to date![/bold green]")
            else:
                console.print("[bold yellow]Tools installed, but the Python env needs attention (see above).[/bold yellow]")
        except Exception as e:
            console.print(f"[bold red]Error during setup:[/bold red] {e}")
            sys.exit(1)

def download_file(url: str, dest_path: Path, debug: bool = False, console=None):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Some CDNs (e.g. releases.astral.sh) reject urllib's default
    # "Python-urllib/x.y" User-Agent with 403: send a neutral browser UA.
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) spinalml-cli")]
    urllib.request.install_opener(opener)

    if debug:
        print(f"Downloading {url}...")
        def report(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = downloaded * 100 / total_size
                sys.stdout.write(f"\rDownloaded: {downloaded / (1024 * 1024):.2f} MB / {total_size / (1024 * 1024):.2f} MB ({percent:.1f}%)")
                sys.stdout.flush()
        urllib.request.urlretrieve(url, str(dest_path), reporthook=report)
        print("\nDownload complete.")
    else:
        from rich.progress import Progress
        with Progress(console=console) as progress:
            task = progress.add_task(f"[cyan]Downloading {dest_path.name}...", total=100)
            def report(block_num, block_size, total_size):
                if total_size > 0:
                    progress.update(task, completed=(block_num * block_size * 100 / total_size))
            urllib.request.urlretrieve(url, str(dest_path), reporthook=report)

def extract_tgz(tgz_path: Path, dest_dir: Path, debug: bool = False, console=None):
    if debug:
        print(f"Extracting {tgz_path.name} to {dest_dir}...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=dest_dir)
        print("Extraction complete.")
    else:
        if console:
            console.print(f"[cyan]Extracting {tgz_path.name}...[/cyan]")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=dest_dir)

def install_oss_cad_suite(url: str, debug: bool, console=None, force: bool = False):
    oss_dir = TOOLS_DIR / "oss-cad-suite"
    manifest = _load_manifest()

    # If directory exists and already matches URL, skip
    if oss_dir.exists() and not force:
        if manifest.get("oss-cad-suite") == url or "oss-cad-suite" not in manifest:
            manifest["oss-cad-suite"] = url
            _save_manifest(manifest)
            msg = "OSS CAD Suite is up to date (skipping download)."
            if debug:
                print(msg)
            elif console:
                console.print(f"[green]{msg}[/green]")
            return

    msg = "Updating OSS CAD Suite to new version..." if oss_dir.exists() else "Installing OSS CAD Suite..."
    if debug:
        print(msg)
    elif console:
        console.print(f"[yellow]{msg}[/yellow]")

    if oss_dir.exists():
        import shutil
        shutil.rmtree(oss_dir, ignore_errors=True)

    tgz_path = TOOLS_DIR / "oss-cad-suite.tgz"
    download_file(url, tgz_path, debug=debug, console=console)
    extract_tgz(tgz_path, TOOLS_DIR, debug=debug, console=console)
    try:
        tgz_path.unlink()
    except Exception:
        pass
    manifest["oss-cad-suite"] = url
    _save_manifest(manifest)

def ensure_wdi_simple(config: dict, debug: bool = False, console=None, force: bool = False) -> Path:
    """Lazily downloads wdi-simple.exe (libwdi CLI) on Windows when WinUSB setup is needed."""
    from .config import get_wdi_simple_url

    url = get_wdi_simple_url(config)
    wdi_bin = TOOLS_DIR / "wdi-simple.exe"
    manifest = _load_manifest()

    if wdi_bin.is_file() and not force and manifest.get("wdi-simple") == url:
        return wdi_bin

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    msg = "Downloading wdi-simple.exe (automatic USB driver installer)..."
    if debug:
        print(msg)
    elif console:
        console.print(f"[cyan]{msg}[/cyan]")

    download_file(url, wdi_bin, debug=debug, console=console)
    manifest["wdi-simple"] = url
    _save_manifest(manifest)
    return wdi_bin


def install_mill(url: str, debug: bool, console=None, force: bool = False):
    is_win = os.name == "nt"
    mill_bin = TOOLS_DIR / ("mill.bat" if is_win else "mill")
    manifest = _load_manifest()

    if mill_bin.exists() and not force:
        if manifest.get("mill") == url:
            msg = "Mill is up to date (skipping download)."
            if debug:
                print(msg)
            elif console:
                console.print(f"[green]{msg}[/green]")
            return

    msg = "Updating Mill to new version..." if mill_bin.exists() else "Installing Mill..."
    if debug:
        print(msg)
    elif console:
        console.print(f"[yellow]{msg}[/yellow]")

    download_file(url, mill_bin, debug=debug, console=console)
    
    if os.name != "nt":
        mill_bin.chmod(0o755)
        
    if debug:
        print("Initializing Mill...")
    else:
        if console:
            console.print("[cyan]Initializing Mill...[/cyan]")
        
    try:
        subprocess.run([str(mill_bin), "--version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        if debug:
            print(f"Warning: Failed to initialize Mill: {e}")
        elif console:
            console.print(f"[yellow]Warning: Failed to initialize Mill automatically: {e}[/yellow]")

    manifest["mill"] = url
    _save_manifest(manifest)

def install_uv(url: str, debug: bool, console=None, force: bool = False):
    """Installs the pinned uv binary into TOOLS_DIR (uv + uvx side by side)."""
    import shutil
    is_win = os.name == "nt"
    uv_bin = TOOLS_DIR / ("uv.exe" if is_win else "uv")
    manifest = _load_manifest()

    if uv_bin.exists() and not force:
        if manifest.get("uv") == url:
            msg = "uv is up to date (skipping download)."
            if debug:
                print(msg)
            elif console:
                console.print(f"[green]{msg}[/green]")
            return

    msg = "Updating uv to new version..." if uv_bin.exists() else "Installing uv..."
    if debug:
        print(msg)
    elif console:
        console.print(f"[yellow]{msg}[/yellow]")

    # uv ships as .tar.gz (posix) or .zip (windows) containing uv (+ uvx) binaries.
    archive_path = TOOLS_DIR / ("uv-download.zip" if is_win else "uv-download.tar.gz")
    extract_dir = TOOLS_DIR / ".uv-extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    download_file(url, archive_path, debug=debug, console=console)
    if is_win:
        extract_zip(archive_path, extract_dir, debug=debug, console=console)
    else:
        extract_tgz(archive_path, extract_dir, debug=debug, console=console)

    for name in ("uv", "uvx"):
        src = next(extract_dir.rglob(f"{name}.exe" if is_win else name), None)
        if src is None or not src.is_file():
            continue
        dest = TOOLS_DIR / (f"{name}.exe" if is_win else name)
        try:
            if dest.exists():
                dest.unlink()
            shutil.move(str(src), str(dest))
        except Exception:
            pass
        if os.name != "nt":
            try:
                dest.chmod(0o755)
            except Exception:
                pass

    try:
        archive_path.unlink()
    except Exception:
        pass
    shutil.rmtree(extract_dir, ignore_errors=True)

    if not uv_bin.exists():
        raise RuntimeError(f"uv installation failed: {uv_bin} not found after extraction.")
    try:
        subprocess.run([str(uv_bin), "--version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        if debug:
            print(f"Warning: Failed to initialize uv: {e}")
        elif console:
            console.print(f"[yellow]Warning: Failed to initialize uv automatically: {e}[/yellow]")

    manifest["uv"] = url
    _save_manifest(manifest)

def extract_zip(zip_path: Path, dest_dir: Path, debug: bool = False, console=None):
    import zipfile
    if debug:
        print(f"Extracting {zip_path.name} to {dest_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
        print("Extraction complete.")
    else:
        if console:
            console.print(f"[cyan]Extracting {zip_path.name}...[/cyan]")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)

def extract_sfx(exe_path: Path, dest_dir: Path, debug: bool = False, console=None):
    if debug:
        print(f"Extracting {exe_path.name} to {dest_dir}...")
    else:
        if console:
            console.print(f"[cyan]Extracting {exe_path.name}...[/cyan]")
    
    try:
        subprocess.run([str(exe_path), "-y", f"-o{dest_dir}"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if debug:
            print("Extraction complete.")
    except Exception as e:
        if console:
            console.print(f"[red]Failed to extract {exe_path.name}: {e}[/red]")
        else:
            print(f"Failed to extract {exe_path.name}: {e}")
        raise

def install_w64devkit(url: str, debug: bool, console=None, force: bool = False):
    w64_dir = TOOLS_DIR / "w64devkit"
    manifest = _load_manifest()

    if w64_dir.exists() and not force:
        if manifest.get("w64devkit") == url or "w64devkit" not in manifest:
            manifest["w64devkit"] = url
            _save_manifest(manifest)
            msg = "w64devkit is up to date (skipping download)."
            if debug:
                print(msg)
            elif console:
                console.print(f"[green]{msg}[/green]")
            return

    exe_path = TOOLS_DIR / "w64devkit.exe"
    download_file(url, exe_path, debug=debug, console=console)
    extract_sfx(exe_path, TOOLS_DIR, debug=debug, console=console)
    try:
        exe_path.unlink()
    except Exception:
        pass
    manifest["w64devkit"] = url
    _save_manifest(manifest)
