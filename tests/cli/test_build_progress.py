from pathlib import Path

from spinalml_cli.build_runner import _update_pnr_progress, run_build


def test_update_pnr_progress_tracks_heap_sa_and_router() -> None:
    state = {"status": "Packing logic clusters..."}

    status = _update_pnr_progress(
        "Info:     at iteration #12, type ALL: wirelen solved = 88293, spread = 166264, legal = 272365; time = 7.45s",
        state,
    )
    assert status == "Placing (HeAP #12, legal=272365)"

    status = _update_pnr_progress(
        "Info:   at iteration #25: temp = 0.000000, timing cost = 1283, wirelen = 181593",
        state,
    )
    assert status == "Placing (SA #25, wirelen=181593)"

    status = _update_pnr_progress(
        "Info:     iter=13 wires=238739 overused=457 overuse=459 archfail=NA",
        state,
    )
    assert status == "Routing (iter=13, overused=457, best=457)"

    status = _update_pnr_progress(
        "Info:     iter=17 wires=240233 overused=501 overuse=501 archfail=NA",
        state,
    )
    assert status == "Routing (iter=17, overused=501, best=457)"


def test_skip_yosys_fails_without_existing_synth_json(tmp_path: Path) -> None:
    rc = run_build(out_dir=tmp_path, board="tang-primer-20k-ddr3", skip_yosys=True)
    assert rc == 1


def test_skip_yosys_rejects_synth_only(tmp_path: Path) -> None:
    rc = run_build(out_dir=tmp_path, board="tang-primer-20k-ddr3", skip_yosys=True, synth_only=True)
    assert rc == 1


def test_default_sdc_resolves_against_project_root(tmp_path: Path, monkeypatch) -> None:
    """Ensures relative default_sdc is found even when invoked outside project_root."""
    import spinalml_cli.build_runner as br

    project_root = tmp_path / "repo"
    sdc = project_root / "boards" / "constraints" / "test.sdc"
    sdc.parent.mkdir(parents=True)
    sdc.write_text("create_clock -name clk -period 37.037 [get_ports {io_sys_clk}]\n", encoding="utf-8")

    out_dir = tmp_path / "hw"
    out_dir.mkdir()
    synth_json = out_dir / "synth.json"
    synth_json.write_text("{}", encoding="utf-8")
    cst = out_dir / "pins.cst"
    cst.write_text("", encoding="utf-8")
    log_path = out_dir / "build.log"

    seen_cmd = []

    class DummyProc:
        stdout = []
        returncode = 1

        def wait(self):
            return 1

    def fake_popen(cmd, **kwargs):
        seen_cmd.extend(cmd)
        return DummyProc()

    monkeypatch.chdir(tmp_path)  # outside project_root!
    monkeypatch.setattr(br, "get_bin_path", lambda name: name)
    monkeypatch.setattr(br.subprocess, "Popen", fake_popen)

    board_cfg = {
        "clk_freq": 27_000_000,
        "build": {
            "pnr_tool": "nextpnr-himbaechel",
            "pnr_args": [],
            "default_sdc": "boards/constraints/test.sdc",
        },
    }
    with open(log_path, "w", encoding="utf-8") as lf:
        br._execute_nextpnr(
            board_cfg=board_cfg,
            synth_json=synth_json,
            hw_build_dir=out_dir,
            adapted_cst=cst,
            final_clk_mhz=27.0,
            project_root=project_root,
            eda_env={},
            log_file=lf,
        )

    assert "--sdc" in seen_cmd
    assert "--freq" not in seen_cmd
