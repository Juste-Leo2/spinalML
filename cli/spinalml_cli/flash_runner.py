# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

import os
import shutil
import sys
import time
import hashlib
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .config import CLI_DIR, DEFAULT_BOARD, TOOLS_DIR, get_bin_path, get_project_root, load_config
from .board import load_board_config
from .build_runner import get_eda_env
from .installer import ensure_wdi_simple
from .usb_driver import (
    ERROR_CANCELLED,
    LINUX_UDEV_RULE_PATH,
    build_linux_udev_rule,
    check_winusb_needed,
    get_windows_usb_services,
    has_linux_udev_rule,
    install_linux_udev_rule,
    install_winusb_elevated,
    is_linux_usb_permission_error,
    parse_usb_id,
)

console = Console()


def _run_programmer_streaming(cmd: list[str], cwd: Path, env: dict) -> Tuple[int, str]:
    """Runs the programmer, streaming stdout/stderr live while capturing text for diagnostics."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    proc.wait()
    return proc.returncode, "".join(lines)


def _resolve_flash_usb_ids(flash_cfg: Dict[str, Any]) -> Optional[Tuple[int, int, int]]:
    vid_raw = flash_cfg.get("usb_vid")
    pid_raw = flash_cfg.get("usb_pid")
    if not vid_raw or not pid_raw:
        return None
    return parse_usb_id(vid_raw), parse_usb_id(pid_raw), int(flash_cfg.get("usb_interface", 0))


def _try_auto_install_winusb(flash_cfg: Dict[str, Any]) -> bool:
    """Attempts to install WinUSB on the board's JTAG interface (MI_00) on Windows."""
    ids = _resolve_flash_usb_ids(flash_cfg)
    if ids is None:
        return False
    vid, pid, interface = ids

    needed, reason = check_winusb_needed(vid, pid, interface)
    if not needed:
        if reason == "device_not_connected":
            console.print(
                f"[yellow]USB device {vid:04X}:{pid:04X} (Interface {interface}) is not currently connected; "
                "check that the board USB cable is plugged in.[/yellow]"
            )
        return False

    console.print(
        f"\n[bold yellow]Windows USB driver fix:[/bold yellow] "
        f"device [cyan]{vid:04X}:{pid:04X} (Interface {interface})[/cyan] is not bound to [green]WinUSB[/green] "
        f"({reason})."
    )
    console.print(
        "[dim]Only Interface 0 (JTAG) will be switched to WinUSB; Interface 1 (UART COM port) stays untouched.[/dim]"
    )

    try:
        cfg = load_config()
        wdi_exe = ensure_wdi_simple(cfg, console=console)
        with console.status("[cyan]Installing WinUSB driver (approve the Windows UAC prompt)...[/cyan]"):
            rc = install_winusb_elevated(
                wdi_exe,
                vid=vid,
                pid=pid,
                interface=interface,
                desc=f"JTAG Debugger (Interface {interface})",
                rescan_first=(reason == "interface_missing"),
            )
    except Exception as e:
        console.print(f"[bold red]Automatic WinUSB install failed:[/bold red] {e}")
        return False

    if rc == ERROR_CANCELLED:
        console.print("[yellow]Driver installation cancelled by user (UAC prompt declined).[/yellow]")
        return False

    # Wait briefly for Windows PnP to finish binding the new WinUSB driver.
    time.sleep(1.0)
    services = get_windows_usb_services(vid, pid, interface)
    if rc == 0 or (services and all(s.lower() == "winusb" for s in services)):
        console.print(f"[bold green][✓] WinUSB installed on {vid:04X}:{pid:04X} (Interface {interface})![/bold green]")
        return True

    console.print(
        f"[bold red][✗] wdi-simple.exe exited with code {rc} "
        f"(active service: {', '.join(services) or '<none>'}).[/bold red]"
    )
    return False


def _try_auto_install_linux_udev(flash_cfg: Dict[str, Any], output: str) -> bool:
    """Shows the exact udev rule & sudo command and asks [y/N] in the same terminal."""
    if not is_linux_usb_permission_error(output):
        return False

    ids = _resolve_flash_usb_ids(flash_cfg)
    if ids is None:
        return False
    vid, pid, _interface = ids

    if has_linux_udev_rule(vid, pid):
        console.print(
            f"[yellow]A udev rule for {vid:04x}:{pid:04x} already exists under /etc/udev/rules.d/. "
            "Try unplugging and replugging the board USB cable.[/yellow]"
        )
        return False

    rule_line = build_linux_udev_rule(vid, pid)
    manual_cmd = f'echo \'{rule_line}\' | sudo tee {LINUX_UDEV_RULE_PATH} && sudo udevadm control --reload-rules && sudo udevadm trigger'

    console.print(
        f"\n[bold yellow]Linux USB permission fix:[/bold yellow] "
        f"access to [cyan]{vid:04x}:{pid:04x}[/cyan] requires a one-time udev rule:"
    )
    console.print(f"  [dim]File   :[/dim] {LINUX_UDEV_RULE_PATH}")
    console.print(f"  [dim]Rule   :[/dim] {rule_line}")
    console.print(f"  [dim]Reload :[/dim] sudo udevadm control --reload-rules && sudo udevadm trigger")

    if not sys.stdin.isatty() or not shutil.which("sudo"):
        console.print("\n[yellow]Run this manually in a terminal, then replug the board:[/yellow]")
        console.print(f"  {manual_cmd}")
        return False

    try:
        answer = input("\nInstall this udev rule now using sudo? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Skipped udev setup.[/yellow]")
        return False

    if answer not in ("y", "yes", "o", "oui"):
        console.print("[yellow]No changes made. You can run it yourself anytime:[/yellow]")
        console.print(f"  {manual_cmd}")
        return False

    rc = install_linux_udev_rule(vid, pid, rule_path=LINUX_UDEV_RULE_PATH)
    if rc != 0:
        console.print(f"[bold red][✗] udev setup failed (exit code {rc}).[/bold red]")
        return False

    time.sleep(1.0)
    console.print(f"[bold green][✓] udev rule installed at {LINUX_UDEV_RULE_PATH}![/bold green]")
    return True


def run_flash(
    bitstream: Optional[Path] = None,
    board: str = DEFAULT_BOARD,
    sram: bool = True,
    flash_mem: bool = False
) -> int:
    """
    Programs the FPGA using openFPGALoader:
    - Auto-resolves bitstream from hw_build/<board>/<bitstream_name> if not specified.
    - Default mode is SRAM (fast volatile, -m).
    - Optional mode is Flash (SPI non-volatile, -f).
    - On Windows, if openFPGALoader fails and the target JTAG interface isn't bound to WinUSB,
      automatically runs wdi-simple.exe (via UAC) and retries once.
    """
    project_root = get_project_root()

    # 1. Load board configuration
    try:
        board_cfg = load_board_config(board)
    except Exception as e:
        console.print(f"[bold red]Error loading board profile '{board}': {e}[/bold red]")
        return 1

    board_slug = board_cfg["file_path"].stem
    flash_cfg = board_cfg.get("flash", {})
    prog_tool = flash_cfg.get("programmer", "openFPGALoader")
    board_target = flash_cfg.get("board_target", board_slug.replace("-", ""))

    # 2. Resolve bitstream file
    target_bitstream: Optional[Path] = None
    if bitstream:
        candidate = bitstream if bitstream.is_absolute() else (project_root / bitstream).resolve()
        if candidate.exists():
            target_bitstream = candidate
        else:
            console.print(f"[bold red]Error: Specified bitstream file does not exist: {candidate}[/bold red]")
            return 1
    else:
        bitstream_name = board_cfg.get("build", {}).get("bitstream_name", "top.fs")
        hw_build_root = project_root / "hw_build"
        candidates = []
        if hw_build_root.exists():
            candidates = sorted(
                (p for p in hw_build_root.rglob(bitstream_name) if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if candidates:
            target_bitstream = candidates[0]
            if len(candidates) > 1:
                console.print("[yellow]Multiple bitstreams found, using the most recent:[/yellow]")
                for cand in candidates[:5]:
                    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(cand.stat().st_mtime))
                    marker = "->" if cand == target_bitstream else "  "
                    console.print(f"  {marker} {cand.relative_to(project_root)} ({stamp})")
                console.print("[yellow]Hint: pass an explicit path to flash another variant.[/yellow]")
        else:
            # Check legacy build/ directory
            legacy_path = project_root / "build" / board_slug / bitstream_name
            if legacy_path.exists():
                target_bitstream = legacy_path
            else:
                default_path = project_root / "hw_build" / board_slug / bitstream_name
                console.print(f"[bold red]Error: No bitstream found at {default_path}[/bold red]")
                console.print(f"[yellow]Please run 'spinalml build --board {board}' first to generate the bitstream.[/yellow]")
                return 1

    # 3. Determine flash mode (SRAM vs SPI Flash)
    if flash_mem:
        mode_flag = "-f"
        target_mode_desc = "SPI Flash (Non-Volatile / Persistent)"
    else:
        mode_flag = "-m"
        target_mode_desc = "SRAM (Volatile / Fast Load)"

    size_kib = target_bitstream.stat().st_size / 1024.0
    rel_bitstream = target_bitstream.relative_to(project_root) if target_bitstream.is_relative_to(project_root) else target_bitstream
    sha = hashlib.sha256(target_bitstream.read_bytes()).hexdigest()

    # Display programmer panel
    info_text = Text()
    info_text.append("Programmer : ", style="bold")
    info_text.append(f"{prog_tool} (JTAG / USB)\n", style="cyan")
    info_text.append("Board      : ", style="bold")
    info_text.append(f"{board_cfg['name']} ({board_target})\n", style="cyan")
    info_text.append("Target     : ", style="bold")
    info_text.append(f"{target_mode_desc}\n", style="magenta")
    info_text.append("File       : ", style="bold")
    info_text.append(f"{rel_bitstream} ({size_kib:.1f} KiB)\n", style="green")
    info_text.append("SHA-256    : ", style="bold")
    info_text.append(f"{sha[:16]}...\n", style="green")

    console.print(Panel(info_text, title="[bold cyan]spinalML Device Programmer[/bold cyan]", border_style="cyan"))
    if flash_mem:
        console.print("[yellow]Note: SPI flash is only booted after a power cycle; the FPGA keeps running the previous SRAM image until then.[/yellow]")

    prog_bin = get_bin_path(prog_tool)
    cmd = [str(prog_bin), "-b", board_target, mode_flag, str(target_bitstream)]

    eda_env = get_eda_env()
    t0 = time.time()

    try:
        console.print(f"[bold yellow]Connecting to probe and flashing {target_bitstream.name}...[/bold yellow]")
        returncode, _output = _run_programmer_streaming(cmd, cwd=project_root, env=eda_env)

        if returncode != 0 and prog_tool.lower() == "openfpgaloader":
            fixed = False
            if os.name == "nt":
                fixed = _try_auto_install_winusb(flash_cfg)
            elif sys.platform.startswith("linux"):
                fixed = _try_auto_install_linux_udev(flash_cfg, _output)
            if fixed:
                console.print(f"\n[bold yellow]Retrying flash of {target_bitstream.name}...[/bold yellow]")
                t0 = time.time()
                returncode, _output = _run_programmer_streaming(cmd, cwd=project_root, env=eda_env)

        elapsed = time.time() - t0

        if returncode == 0:
            console.print(f"\n[bold green][✓] FPGA configured successfully in {elapsed:.1f}s! Board is live.[/bold green]")
            return 0
        else:
            console.print(f"\n[bold red][✗] Programming failed with returncode {returncode}.[/bold red]")
            if os.name == "nt":
                console.print("[yellow]Hint: Ensure your board USB cable is connected. If WinUSB setup failed, you can also use Zadig manually on Interface 0.[/yellow]")
            elif sys.platform.startswith("linux"):
                console.print("[yellow]Hint: Ensure your board USB cable is connected. If udev rules were just installed, try unplugging and replugging the board.[/yellow]")
            else:
                console.print("[yellow]Hint: Ensure your board USB cable is connected and probe permissions are configured.[/yellow]")
            return returncode
    except KeyboardInterrupt:
        console.print("\n[yellow]Programming interrupted by user.[/yellow]")
        return 130
    except Exception as e:
        console.print(f"\n[bold red]Error executing {prog_tool}: {e}[/bold red]")
        return 1
