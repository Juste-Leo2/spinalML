# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Windows USB driver detection & automated WinUSB setup via libwdi (wdi-simple.exe)."""

from __future__ import annotations

import ctypes
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path
from typing import List, Tuple, Union

LINUX_UDEV_RULE_PATH = Path("/etc/udev/rules.d/99-spinalml-jtag.rules")


ERROR_CANCELLED = 1223
SEE_MASK_NOCLOSEPROCESS = 0x00000040
SW_HIDE = 0
INFINITE = 0xFFFFFFFF

CM_LOCATE_DEVNODE_NORMAL = 0
CR_SUCCESS = 0


def parse_usb_id(value: Union[str, int]) -> int:
    if isinstance(value, int):
        return value
    return int(str(value).strip(), 16)


def _get_present_usb_services(usb_subkey: str) -> List[str]:
    """Reads bound Service names for currently connected instances under USB\\<usb_subkey>.

    Uses CM_Locate_DevNodeW to ignore disconnected (CM_PROB_PHANTOM) registry entries.
    """
    if os.name != "nt":
        return []
    import winreg

    cfgmgr32 = ctypes.WinDLL("cfgmgr32")
    key_path = rf"SYSTEM\CurrentControlSet\Enum\USB\{usb_subkey}"
    services: List[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as parent:
            idx = 0
            while True:
                try:
                    inst_name = winreg.EnumKey(parent, idx)
                except OSError:
                    break
                idx += 1

                instance_id = rf"USB\{usb_subkey}\{inst_name}"
                devinst = wintypes.DWORD(0)
                if cfgmgr32.CM_Locate_DevNodeW(
                    ctypes.byref(devinst), instance_id, CM_LOCATE_DEVNODE_NORMAL
                ) != CR_SUCCESS:
                    continue

                try:
                    with winreg.OpenKey(parent, inst_name) as inst:
                        try:
                            service_val, _ = winreg.QueryValueEx(inst, "Service")
                            services.append(str(service_val).strip())
                        except FileNotFoundError:
                            services.append("")
                except OSError:
                    continue
    except FileNotFoundError:
        return []
    return services


def get_windows_usb_services(vid: int, pid: int, interface: int) -> List[str]:
    """Returns bound kernel driver Service names for currently present VID/PID MI_xx devices."""
    return _get_present_usb_services(f"VID_{vid:04X}&PID_{pid:04X}&MI_{interface:02d}")


def is_windows_usb_parent_present(vid: int, pid: int) -> bool:
    """Returns True if the composite parent USB\\VID_xxxx&PID_xxxx is currently connected."""
    return bool(_get_present_usb_services(f"VID_{vid:04X}&PID_{pid:04X}"))


def check_winusb_needed(vid: int, pid: int, interface: int) -> Tuple[bool, str]:
    """Returns (should_install, reason) for the target composite JTAG interface on Windows."""
    if os.name != "nt":
        return False, "not_windows"

    mi_services = get_windows_usb_services(vid, pid, interface)
    if mi_services:
        if all(s.lower() == "winusb" for s in mi_services):
            return False, "already_winusb"
        desc = ", ".join(s or "<none>" for s in mi_services)
        return True, f"current_service={desc}"

    if is_windows_usb_parent_present(vid, pid):
        return True, "interface_missing"

    return False, "device_not_connected"


class _SHELLEXECUTEINFOW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIconOrMonitor", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def install_winusb_elevated(
    wdi_exe: Path,
    vid: int,
    pid: int,
    interface: int,
    desc: str = "JTAG Debugger (Interface 0)",
    rescan_first: bool = False,
) -> int:
    """Runs wdi-simple.exe with UAC elevation to bind WinUSB to the target interface.

    When rescan_first is True (e.g. MI_00 was just uninstalled without replugging),
    runs `pnputil /scan-devices` first inside the same elevated prompt so Windows
    re-enumerates the missing interface before wdi-simple runs.
    """
    if os.name != "nt":
        raise RuntimeError("install_winusb_elevated is only supported on Windows")

    tmp_dir = tempfile.mkdtemp(prefix="spinalml_wdi_")
    try:
        wdi_path = str(wdi_exe.resolve())
        wdi_args = [
            "-v", f"0x{vid:04X}",
            "-p", f"0x{pid:04X}",
            "-i", str(interface),
            "-t", "0",
            "-n", desc,
            "-d", tmp_dir,
            "-s",
        ]

        if rescan_first:
            wdi_cmd = subprocess.list2cmdline([wdi_path] + wdi_args)
            lp_file = os.environ.get("COMSPEC", "cmd.exe")
            # Single elevated prompt: rescan PnP hardware changes, wait briefly, then run wdi-simple.
            lp_params = f'/d /c "pnputil /scan-devices >nul & ping -n 2 127.0.0.1 >nul & {wdi_cmd}"'
        else:
            lp_file = wdi_path
            lp_params = subprocess.list2cmdline(wdi_args)

        sei = _SHELLEXECUTEINFOW()
        sei.cbSize = ctypes.sizeof(_SHELLEXECUTEINFOW)
        sei.fMask = SEE_MASK_NOCLOSEPROCESS
        sei.lpVerb = "runas"
        sei.lpFile = lp_file
        sei.lpParameters = lp_params
        sei.lpDirectory = tmp_dir
        sei.nShow = SW_HIDE

        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32
        if not shell32.ShellExecuteExW(ctypes.byref(sei)):
            err = ctypes.GetLastError()
            if err == ERROR_CANCELLED:
                return ERROR_CANCELLED
            raise OSError(err, f"ShellExecuteExW failed for {lp_file}")

        if not sei.hProcess:
            return 0
        try:
            kernel32.WaitForSingleObject(sei.hProcess, INFINITE)
            exit_code = wintypes.DWORD(0)
            kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(exit_code))
            return int(exit_code.value)
        finally:
            kernel32.CloseHandle(sei.hProcess)
    finally:
        # Elevated wdi-simple.exe may create admin-owned files (e.g. license/); never fail the flow on cleanup.
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_linux_udev_rule(vid: int, pid: int) -> str:
    return (
        f'SUBSYSTEM=="usb", ATTR{{idVendor}}=="{vid:04x}", ATTR{{idProduct}}=="{pid:04x}", '
        'MODE="0666", TAG+="uaccess"'
    )


def has_linux_udev_rule(vid: int, pid: int, rules_dir: Path = Path("/etc/udev/rules.d")) -> bool:
    """Returns True if any .rules file already mentions both VID and PID."""
    if not rules_dir.is_dir():
        return False
    vid_s = f"{vid:04x}"
    pid_s = f"{pid:04x}"
    for rule_file in sorted(rules_dir.glob("*.rules")):
        try:
            text = rule_file.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        if vid_s in text and pid_s in text:
            return True
    return False


def is_linux_usb_permission_error(output: str) -> bool:
    low = output.lower()
    markers = (
        "permission denied",
        "insufficient permissions",
        "unable to open ftdi device",
        "usb_open() failed",
        "libusb_open",
        "access denied",
    )
    return any(m in low for m in markers)


def build_linux_udev_shell_command(vid: int, pid: int, rule_path: Path = LINUX_UDEV_RULE_PATH) -> str:
    rule_line = build_linux_udev_rule(vid, pid)
    return (
        f"printf '%s\\n' {shlex.quote(rule_line)} > {shlex.quote(str(rule_path))} "
        "&& udevadm control --reload-rules && udevadm trigger"
    )


def install_linux_udev_rule(vid: int, pid: int, rule_path: Path = LINUX_UDEV_RULE_PATH) -> int:
    """Runs sudo in the current terminal (inheriting TTY) to install the udev rule and reload udev."""
    shell_cmd = build_linux_udev_shell_command(vid, pid, rule_path=rule_path)
    res = subprocess.run(["sudo", "sh", "-c", shell_cmd])
    return res.returncode
