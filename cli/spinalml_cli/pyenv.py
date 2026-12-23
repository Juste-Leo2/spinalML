# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Unified uv-managed Python environment (~/.spinalml_tools/.venv).

One environment for everything (CLI, pytest, numpy, onnx, and on-demand torch/onnxruntime),
with package pins declared in cli/config.json under `python_packages`.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import IS_FROZEN, TOOLS_DIR, get_bin_path, load_config

UV_PYTHON = "3.12"
_PIN_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*(==|>=|~=|!=|<=|>|<|===)\s*([^;\s#]+)")


def managed_env_dir() -> Path:
    """TOOLS_DIR/.venv: unified Python environment for CLI and all Python tools."""
    return TOOLS_DIR / ".venv"


def venv_python(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def find_python_interpreter() -> Optional[str]:
    """Unified runtime: the uv-managed env by absolute path (sources and frozen alike)."""
    py = venv_python(managed_env_dir())
    return str(py) if py.exists() else None


def _uv_bin() -> str:
    p = get_bin_path("uv")
    if not p.exists():
        raise RuntimeError(
            f"uv is not installed at {p}. "
            "Run 'spinalml setup' first (uv is installed before any env)."
        )
    return str(p)


def get_package_groups(config: Optional[dict] = None) -> dict:
    """Reads `python_packages` from cli/config.json."""
    cfg = config if config is not None else load_config()
    pkgs = cfg.get("python_packages", {})
    oracle_cfg = pkgs.get("oracle", {})
    if isinstance(oracle_cfg, list):
        oracle_cfg = {"extra_index_url": None, "packages": oracle_cfg}
    return {
        "cli": list(pkgs.get("cli", ["typer>=0.9.0", "requests>=2.31.0", "rich>=13.0.0"])),
        "base": list(pkgs.get("base", ["pytest==8.0.0", "numpy==2.5.5", "onnx==1.23.2"])),
        "oracle": {
            "extra_index_url": oracle_cfg.get("extra_index_url"),
            "packages": list(oracle_cfg.get("packages", ["torch==2.11.0"])),
        },
        "calib": list(pkgs.get("calib", ["onnxruntime==1.32.0"])),
    }


def _parse_pins(specs: List[str]) -> Dict[str, str]:
    pins: Dict[str, str] = {}
    for spec in specs:
        m = _PIN_RE.match(spec)
        if m:
            pins[m.group(1).lower()] = m.group(2) + m.group(3)
    return pins


def _installed_versions(python: Path, packages: List[str]) -> Dict[str, Optional[str]]:
    if not python.exists() or not packages:
        return {p: None for p in packages}
    code = (
        "import json, sys, importlib.metadata as m; "
        "pkgs = json.loads(sys.argv[1]); "
        "out = {}; "
        "\nfor p in pkgs:\n"
        "  try: out[p] = m.version(p)\n"
        "  except Exception: out[p] = None\n"
        "print(json.dumps(out))"
    )
    try:
        res = subprocess.run(
            [str(python), "-c", code, json.dumps(packages)],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode == 0:
            return json.loads(res.stdout)
    except Exception:
        pass
    return {p: None for p in packages}


def _run(cmd: List[str], label: str, debug: bool = False, console=None) -> None:
    if debug:
        print(f"$ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=not debug, text=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or "").strip().splitlines()
        tail = "\n".join(err[-8:]) if err else "no output"
        raise RuntimeError(f"{label} failed:\n{tail}")


def _is_running_in_env(env_dir: Path) -> bool:
    try:
        return Path(sys.prefix).resolve() == env_dir.resolve()
    except Exception:
        return False


def _version_matches(installed_ver: str, pin: str) -> bool:
    if not pin.startswith("=="):
        return True
    expected = pin[2:]
    if installed_ver == expected:
        return True
    # PyTorch CPU wheels report PEP 440 local suffix (e.g. "2.11.0+cpu") for pin "==2.11.0".
    return "+" not in expected and installed_ver.split("+", 1)[0] == expected


def _specs_need_install(python: Path, specs: List[str]) -> bool:
    pins = _parse_pins(specs)
    if not pins:
        return False
    installed = _installed_versions(python, list(pins.keys()))
    for pkg, pin in pins.items():
        ver = installed.get(pkg)
        if ver is None or not _version_matches(ver, pin):
            return True
    return False


def ensure_managed_env(
    debug: bool = False,
    console=None,
    force: bool = False,
    config: Optional[dict] = None,
) -> Path:
    """Ensures ~/.spinalml_tools/.venv exists (Python 3.12) and has CLI + base packages."""
    env_dir = managed_env_dir()
    py = venv_python(env_dir)
    uv = _uv_bin()
    groups = get_package_groups(config)
    specs = groups["cli"] + groups["base"]

    in_env = _is_running_in_env(env_dir)
    if not py.exists() or (force and not in_env):
        msg = f"Setting up unified Python {UV_PYTHON} env at {env_dir}..."
        if debug:
            print(msg)
        elif console:
            console.print(f"[cyan]{msg}[/cyan]")
        _run([uv, "venv", "-p", UV_PYTHON, "--clear", str(env_dir)],
             "managed env creation", debug=debug, console=console)
    elif force and in_env and os.name == "nt":
        warn = ("Running inside active ~/.spinalml_tools/.venv on Windows; "
                "updating packages in place instead of recreating python.exe.")
        if debug:
            print(warn)
        elif console:
            console.print(f"[yellow]{warn}[/yellow]")

    if force or _specs_need_install(py, specs):
        msg = "Installing base Python dependencies (pytest, numpy, onnx)..."
        if debug:
            print(msg)
        elif console:
            console.print(f"[cyan]{msg}[/cyan]")
        _run([uv, "pip", "install", "--python", str(py), *specs],
             "managed env install", debug=debug, console=console)

    ok, detail = check_env(py)
    if not ok:
        raise RuntimeError(f"managed env verification failed: {detail}")

    done = f"managed env ready: {py}"
    if debug:
        print(done)
    elif console:
        console.print(f"[green]{done}[/green]")
    return py


def ensure_package_group(
    group: str,
    console=None,
    debug: bool = False,
) -> str:
    """Ensures a package group from config.json ('base', 'oracle', 'calib') is installed."""
    groups = get_package_groups()
    if group == "oracle":
        oracle_cfg = groups["oracle"]
        specs = oracle_cfg["packages"]
        extra_index_url = oracle_cfg.get("extra_index_url")
    elif group in ("base", "calib", "cli"):
        specs = groups[group]
        extra_index_url = None
    else:
        raise ValueError(f"Unknown package group: {group}")

    py = venv_python(managed_env_dir())
    if not py.exists():
        py = ensure_managed_env(debug=debug, console=console)

    if _specs_need_install(py, specs):
        uv = _uv_bin()
        msg = f"Installing '{group}' Python packages ({', '.join(specs)})..."
        if debug:
            print(msg)
        elif console:
            console.print(f"[cyan]{msg}[/cyan]")
        cmd = [uv, "pip", "install", "--python", str(py)]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
        cmd.extend(specs)
        _run(cmd, f"{group} package install", debug=debug, console=console)

    return str(py)


def check_env(python: Path) -> Tuple[bool, str]:
    """Verifies the unified venv python: exists, is 3.12, uses its own prefix, imports base modules."""
    if not python.exists():
        return False, f"{python} does not exist"
    mods = "typer,rich,requests,pytest,numpy,onnx"
    code = (
        "import sys, importlib.util; "
        f"mods='{mods}'.split(','); "
        "missing=[m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(sys.version.split()[0] + '|' + sys.prefix + '|' + ','.join(missing)); "
    )
    try:
        res = subprocess.run([str(python), "-c", code],
                             capture_output=True, text=True, timeout=60)
    except Exception as e:
        return False, f"could not execute {python}: {e}"
    if res.returncode != 0:
        return False, f"{python} -c failed: {(res.stderr or '').strip()[-200:]}"
    try:
        version, prefix, missing = res.stdout.strip().split("|")
    except ValueError:
        return False, f"unexpected check output: {res.stdout.strip()[-200:]}"
    if not version.startswith(UV_PYTHON + "."):
        return False, f"python {version}, expected {UV_PYTHON}.x"
    if Path(prefix).resolve() != python.parent.parent.resolve():
        return False, f"prefix leak: {prefix} (interpreter: {python})"
    if missing:
        return False, f"missing modules: {missing}"
    return True, f"python {version}, {len(mods.split(','))} modules ok"


def doctor_data() -> List[Dict[str, str]]:
    """Health rows for `spinalml doctor` / end-of-setup report."""
    env_dir = managed_env_dir()
    ok, detail = check_env(venv_python(env_dir))
    out = [{
        "env": "managed",
        "path": str(env_dir),
        "status": "OK" if ok else "FAIL",
        "detail": detail,
    }]
    exe = Path(sys.executable)
    if IS_FROZEN:
        home = "frozen"
    else:
        try:
            in_managed = exe.resolve().is_relative_to(env_dir.resolve())
        except Exception:
            in_managed = False
        home = "managed" if (env_dir.exists() and in_managed) else "EXTERNAL"
    out.append({
        "env": "cli-process",
        "path": str(exe),
        "status": home,
        "detail": "interpreter running this CLI",
    })
    return out


def print_doctor(debug: bool = False, console=None) -> bool:
    """Prints the env health table. Returns True iff the managed env is OK."""
    rows = doctor_data()
    ok = all(r["status"] == "OK" for r in rows if r["env"] != "cli-process")
    if debug or console is None:
        for r in rows:
            print(f"[{r['status']}] {r['env']:12s} {r['path']} :: {r['detail']}")
    else:
        from rich.table import Table
        table = Table(title="Python environment (uv-managed)", border_style="blue")
        table.add_column("Env", style="bold")
        table.add_column("Path")
        table.add_column("Status")
        table.add_column("Detail", style="dim")
        for r in rows:
            color = {"OK": "green", "managed": "green", "frozen": "green",
                     "EXTERNAL": "yellow"}.get(r["status"], "red")
            table.add_row(r["env"], r["path"], f"[{color}]{r['status']}[/{color}]", r["detail"])
        console.print(table)
    if not ok:
        hint = "Run 'spinalml setup' to (re)create it."
        if debug or console is None:
            print(hint)
        else:
            console.print(f"[bold red]{hint}[/]")
    return ok


def pylibs_data() -> List[Dict[str, str]]:
    """Pinned vs installed versions for `spinalml pylibs`."""
    groups = get_package_groups()
    required_pins = _parse_pins(groups["cli"] + groups["base"])
    optional_pins = _parse_pins(groups["oracle"]["packages"] + groups["calib"])
    all_pins = {**required_pins, **optional_pins}

    py = venv_python(managed_env_dir())
    if not py.exists():
        return [
            {
                "group": "required" if pkg in required_pins else "on-demand",
                "package": pkg,
                "pinned": pin,
                "installed": "-",
                "status": "NO ENV",
            }
            for pkg, pin in sorted(all_pins.items())
        ]

    installed = _installed_versions(py, list(all_pins.keys()))
    rows = []
    for pkg, pin in sorted(all_pins.items()):
        is_req = pkg in required_pins
        ver = installed.get(pkg)
        if ver is None:
            status = "MISSING" if is_req else "ON-DEMAND"
        elif not _version_matches(ver, pin):
            status = "DRIFT"
        else:
            status = "OK"
        rows.append({
            "group": "required" if is_req else "on-demand",
            "package": pkg,
            "pinned": pin,
            "installed": ver or "-",
            "status": status,
        })
    return rows


def print_pylibs(debug: bool = False, console=None) -> bool:
    """Prints pinned-vs-installed table. Returns True iff no MISSING/DRIFT/NO ENV."""
    rows = pylibs_data()
    ok = all(r["status"] in ("OK", "ON-DEMAND") for r in rows)
    if debug or console is None:
        for r in rows:
            print(f"[{r['status']}] {r['group']:10s} {r['package']:15s} pinned={r['pinned']:10s} installed={r['installed']}")
    else:
        from rich.table import Table
        table = Table(title="Python libs (~/.spinalml_tools/.venv): pinned vs installed", border_style="blue")
        table.add_column("Group", style="dim")
        table.add_column("Package", style="bold")
        table.add_column("Pinned")
        table.add_column("Installed")
        table.add_column("Status")
        for r in rows:
            color = {"OK": "green", "ON-DEMAND": "cyan", "DRIFT": "yellow"}.get(r["status"], "red")
            table.add_row(r["group"], r["package"], r["pinned"], r["installed"],
                          f"[{color}]{r['status']}[/{color}]")
        console.print(table)
    return ok
