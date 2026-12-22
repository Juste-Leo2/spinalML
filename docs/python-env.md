# Python environment (uv-managed)

> Single source of truth for pins: `cli/config.json` (`python_packages`) + `/requirements.txt`.
> No manual virtualenv setup is required: `python cli/main.py` auto-bootstraps `~/.spinalml_tools/.venv`.

## 1. Layout — 1 unified env (`~/.spinalml_tools/.venv`)

| Group | Source | Packages | Installed… |
| ----- | ------ | -------- | ---------- |
| `cli` | `/requirements.txt` / `config.json` | typer, requests, rich | …on first `python cli/main.py` launch |
| `base` | `config.json` | pytest, numpy, onnx (`==`) | …by `setup` (or auto-setup on work commands) |
| `oracle` | `config.json` | torch CPU (`==`) | …on demand by `test-all-oracle` |
| `calib` | `config.json` | onnxruntime (`==`) | …on demand by `import --calib` |

`/requirements.txt` (repo root) holds the minimal CLI set (`typer`, `requests`, `rich`) used by PyInstaller standalone binary builds (`release-binaries.yml`) and the first-run bootstrap.

**Single-runtime rule.** From sources, `cli/main.py` automatically re-executes inside `~/.spinalml_tools/.venv` (Python 3.12) once bootstrapped. All Python subprocesses (`test-all-oracle`, `import`) spawn `~/.spinalml_tools/.venv` by absolute path—from sources and frozen binary alike.

## 2. Flows

```bash
# Clone and run directly with any system Python (auto-bootstraps uv + ~/.spinalml_tools/.venv)
python cli/main.py --help            # lightweight: installs CLI deps only
python cli/main.py setup             # tools + base env (pytest, numpy, onnx)

python cli/main.py doctor            # health: interpreter, modules, process
python cli/main.py pylibs            # pinned vs installed packages
python cli/main.py uv --version      # managed uv (0.12.18 pinned)
```

Work commands (`compile`, `test`, `import`, `build`, `flash`, `test-all*`) check if the toolchain + base env are present and automatically run `setup` on first use if missing.

## 3. Adding a dependency

1. Add the pin to `cli/config.json` under `python_packages` (`==` for managed groups).
2. Re-run `python cli/main.py setup` (or let the on-demand group install it).
3. Check `python cli/main.py pylibs` and `python cli/main.py doctor`.

## 4. Platform policy

- The PyInstaller exe is CLI-only (`typer`/`rich`/`requests`). Heavy sets (`pytest`, `numpy`, `onnx`, `torch`, `onnxruntime`) live in `~/.spinalml_tools/.venv`, never in the exe — keeping the standalone binary ~15 MB while sharing the same `cli/config.json` pins.

## 5. Hygiene rules (never break these)

- Explicit managed interpreters by absolute path in all critical code paths.
  Never a bare `python3`/`python` from PATH (a silent wrong interpreter is
  worse than a loud error).
- Never inherit `PYTHONHOME` into test subprocesses (the oss-cad-suite
  `environment` script sets it to the suite's vendored python).
- Env failures are loud with the offending path (`doctor`), never silent.
- Versions are manifested (pins + installer manifest + checks), never assumed.

## 6. Lessons learned (why these rules exist)

1. **The cocotb bug was resolution, never version.** Three interpreters piled
   up (pyenv shims, `/usr/bin`, `.venv`); bare-PATH fallbacks (`shutil.which`)
   silently picked the wrong one; each stage (build, link, runtime libpython)
   could resolve differently. Proven by poisoning: a fake `python3` shim first
   in PATH is picked by the old code and ignored by the new resolver; 3.12 +
   cocotb 1.9.2 pass clean in a fresh uv env. Do not "fix" this by changing
   Python versions.
2. **`uv pip sync` drops transitive deps.** It installs only the literally
   listed set (`pluggy`, `annotated_doc` missing → dead CLI). We use
   `uv venv --clear` + `uv pip install -r` instead: exactness comes from the
   emptied venv, closure from the resolver.
3. **`sim_build/` caches absolute venv paths.** After any env move/rebuild,
   `make` fails with `No rule to make target '.../.venv/.../verilator.cpp'`.
   Fix: `rm -rf sim_build` (gitignored build artifact). Always wipe it when
   envs move.
4. **`PYTHONHOME` is lethal.** Pointed at the suite's vendored python, the
   interpreter cannot even boot (`No module named 'encodings'`). `setup_tool_env()`
   strips it from every test subprocess env; never source the suite's
   `environment` script on the test side.
5. **CDN blocks urllib's default User-Agent.** `releases.astral.sh` answers
   403 to `Python-urllib/x.y` (curl works). `download_file()` sends a neutral
   browser UA for all tools.
6. **No `.python-version` magic.** The old file said `3.12.1` while 3.12.3 was
   in use: obsolete and contradictory. Every `uv` call passes `-p 3.12`
   explicitly (one-line switch to 3.11 if ever needed).
7. **Ordre des contraintes CST sans effet.** `pins.cst` adapté suit l'ordre
   des ports du top, pas celui du `.cst` board : nextpnr le consomme comme un
   set. Seul le contenu compte (prouvé byte-identique à l'ancien sur les deux
   nommages).
8. **Bitstreams move with RTL.** `examples/Mnist/top.fs` went stale across
   PRs #10/#11 (8 RTL files changed, LUT 10 219 → 10 265) without refresh.
   Any PR touching `spinalML/src` must rebuild + refresh `top.fs` (or record
   why not).
