import os
from pathlib import Path

import spinalml_cli.installer as installer


def test_ensure_uv_skips_when_binary_exists(tmp_path: Path, monkeypatch) -> None:
    uv_name = "uv.exe" if os.name == "nt" else "uv"
    (tmp_path / uv_name).write_bytes(b"ok")
    called = []
    monkeypatch.setattr(installer, "TOOLS_DIR", tmp_path)
    monkeypatch.setattr(installer, "install_uv", lambda *a, **k: called.append((a, k)))

    installer.ensure_uv(debug=True)
    assert called == []


def test_ensure_uv_installs_when_missing(tmp_path: Path, monkeypatch) -> None:
    import spinalml_cli.config as cfg

    called = []
    monkeypatch.setattr(installer, "TOOLS_DIR", tmp_path / "tools")
    monkeypatch.setattr(cfg, "load_config", lambda: {"tools": {}})
    monkeypatch.setattr(cfg, "get_uv_url", lambda c: "https://example.invalid/uv.zip")
    monkeypatch.setattr(installer, "install_uv", lambda url, debug=False, console=None: called.append((url, debug)))

    installer.ensure_uv(debug=True)
    assert (tmp_path / "tools").is_dir()
    assert called == [("https://example.invalid/uv.zip", True)]
