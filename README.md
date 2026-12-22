# jaxrens_active_learning

The **composition root** for active-learning (AL) projects built on
[jaxrens](https://github.com/nunglert/jaxrens) nested sampling. It is the one
place that wires three otherwise independent packages together:

```
jaxrens_active_learning   ← this repo: NS sampler, wiring, project panels, CLI
  ├──▶ remote_handler     AL loop, Sampler/Selector/Evaluator/Trainer stages,
  │                       VASP/ORCA evaluators, MACE/NeuralIL trainers, SLURM
  ├──▶ alviz              dashboard engine + generic panels
  └──▶ jaxrens            nested sampling (runs on the cluster)
```

`alviz` and `remote_handler` never import each other. The dashboard reads a
run's *output files* (`AL_progress.json` + the `calchome` tree) and never
imports `remote_handler`, so you can render a dashboard without installing
the run side.

## Layout

```
src/jaxrens_al/
├── cli.py, cli_args.py, keys.py   entry points + shared argparse/config helpers
├── dashboard/   base install (alviz + ase): read a run, render PDFs
│   ├── run_layout.py              parses AL_progress.json + calchome/<i>/...
│   ├── panel_specs.py, sections.py, section_dashboards.py
│   └── panels/                    project panels (each self-registers)
└── run/         [run] extra (remote_handler + jaxrens): produce a run
    ├── sampler.py                 JaxrensNSSampler
    ├── reference_db.py            Materials Project starting databases
    ├── processing_resolver.py     runs trajectory annotation for panels
    ├── dashboard_hook.py          auto-render dashboards during a run
    ├── processors/                cluster-side trajectory processors
    └── templates/                 body_jaxrens.sh.j2 (SLURM job body)
```

## Install

Dependencies are pinned to public HTTPS git URLs in `pyproject.toml`:

| extra     | adds                                             | needed for                         |
|-----------|--------------------------------------------------|------------------------------------|
| *(base)*  | `alviz`, `ase`, `scikit-learn`, `pyyaml`         | dashboards                         |
| `[run]`   | `remote_handler`, `jaxrens`, `torch-sim`, `spglib` | running AL loops, annotation jobs  |
| `[refdb]` | `mp_api`, `pymatgen`                             | fetching structures from MP        |
| `[dev]`   | `pytest`, `pytest-cov`, `pre-commit`             | development                        |
| `[all]`   | all of the above                                 |                                    |

```bash
pip install -e ".[all]"
```

The version comes from the git tag via setuptools-scm (`jaxrens-al
--version`); it only updates on reinstall. Changes are tracked in
[`CHANGELOG.md`](CHANGELOG.md).

**Locked environment (uv)**: `uv.lock` pins the full dependency tree
(Linux, Python 3.12-3.13):

```bash
uv sync --extra all        # create .venv from uv.lock
uv run pytest              # run inside it
uv lock                    # relock after editing deps in pyproject.toml
uv lock --upgrade          # pull newer versions allowed by pyproject.toml
```

CI checks that the lock is current and that the locked env passes the suite;
`.github/workflows/relock.yml` refreshes it weekly via PR. The `Dockerfile`
builds either a fresh pip install (default target `verify`) or the locked
env (`--target locked`).

## Workflow

### 1. Build a starting database

Seed structures for iteration zero, drawn from a system's Materials Project
phases and expanded into rattled, volume-scaled supercells. Needs `[refdb]`
and `MP_API_KEY`. The system can be an element (`Si`), a formula (`SiO2`) or
a chemical system (`Si-O`; add `--include-subsystems` to also get the end
members).

```bash
export MP_API_KEY=...
jaxrens-al refdb Si si_start.extxyz --target-cutoff 3 \
    --rattle-strengths 0.0 0.2 --n-vol 20 --vol-min 0.9 --vol-max 1.1

# Compound systems have many more polymorphs, so filter them:
jaxrens-al refdb Li-Fe-O lfo_start.extxyz --include-subsystems \
    --max-e-above-hull 0.05 --max-sites 20 --max-per-composition 3
```

Programmatic use: `jaxrens_al.run.reference_db.build_reference_database`.
`examples/reference_db/build_reference_db.py` builds a DFT-labelled
reference set (per-phase EoS scans + a rattled pool) for the `eos` and
`atomic_envs` panels.

### 2. Run an AL loop

`JaxrensNSSampler` (`jaxrens_al.run.sampler`) implements `remote_handler`'s
`Sampler`. Each iteration it writes the latest trained model into the jaxrens
YAML (`backend.checkpoint_path`), runs `jaxrens run` on the cluster and
returns every NS dead point. It does no selection itself. Picking
candidates is a separate selector stage in `remote_handler`'s
`StagedActiveLearningHandler` (`UniformSelector`, `QUESTSSelector`,
`UncertaintySelector`, ...). You can ramp NS settings per iteration with a
`remote_handler.Schedule` that returns dotted jaxrens keys
(`{"run.n_live": 400}`).

Examples (run them with `STUB = True` first, which needs no cluster):

| example                                       | what it shows                                                                       |
|-----------------------------------------------|-------------------------------------------------------------------------------------|
| `examples/simple_al/run_al.py`                | single phase: NS → uniform selector → VASP → NeuralIL                               |
| `examples/two_stage_al/run_al.py`             | MACE-foundation bootstrap with QUESTS diversity, then a NeuralIL ensemble with uncertainty selection |
| `examples/paper_example1_Si_RENS/`            | Si 1–16 GPa: foundation bootstrap, then committee-uncertainty NeuralIL AL           |

The run side needs `REMOTE_HANDLER_CONFIG_DIR` (SSH/cluster config) and
`REMOTE_HANDLER_SLURM_TEMPLATES`, a directory holding your cluster header
together with `body_jaxrens.sh.j2` (find it with `jaxrens_al.template_dir()`).

### 3. Visualize a run

```bash
jaxrens-al dashboard calchome                  # -> calchome/dashboard.pdf + plots/Iteration*.pdf
jaxrens-al dashboard calchome --dry-run        # show the panel layout per iteration
jaxrens-al dashboard calchome --iterations -1  # last recorded iteration only -> dashboard_it<i>.pdf
jaxrens-al dashboard calchome --only sampled_energy_volume neuralil_parity
jaxrens-al dashboard calchome --sections       # + raw NS/DFT/training pages for every iteration dir
jaxrens-al dashboard calchome --recompute      # invalidate panel caches (--force only replots)
```

The dashboard has one page per AL iteration. A panel only appears when its
inputs exist, so early or partial runs, including crashed ones, still render.
Both the staged and the classic `AL_progress.json` schemas are supported, and
the NS file prefix is detected automatically (override with `--prefix`).

Raw artifact directories can be rendered without an `AL_progress.json`:

```bash
jaxrens-al dashboard ns       path/to/ns_sampler/results/output
jaxrens-al dashboard dft      path/to/evaluator_output/evaluator_it0_0.extxyz
jaxrens-al dashboard training path/to/<i>/train/results
```

The `scripts/{al,ns,dft,training}_dashboard.py` wrappers do the same from a
checkout without installing.

#### Configuration

Each dashboard picks up a `dashboard.{yaml,yml,toml,json}` next to its input
(or `--config PATH`). Explicit CLI flags override it, and unknown keys raise an
error. To generate a commented starter file listing every option:

```bash
jaxrens-al dashboard init-config al -o calchome/dashboard.yaml   # or ns / dft / training
```

Panels have no CLI flags. You add, remove and tune them in the config:

```yaml
global: {prefix: mace_sn16, swap-pt: true}
disable: [ns_thermodynamics]
add:                                  # repeatable; unset fields inherit globals
  - {type: steinhardt_expectation, r_cut: 3.5, l: 6}
  - {type: rdf_expectation, cutoff: 6.0, reduction: coordination}
  - {type: ns_thermodynamics, quantity: volume}
  - {type: eos, references: [eos_ref/], target_cutoff: 6.0}
  - {type: phase_grid}
```

Panels that need annotated trajectories (Steinhardt, RDF, phase grid) only
declare that need. The CLI collects all of them and runs a single
`remote_handler` processing job (`--cluster`, `--shard-size`, ...). The
results are cached on disk, so re-rendering with the same panel set doesn't
contact the cluster.

To render dashboards automatically while a loop runs, pass
`DashboardHook()` (`jaxrens_al.run.dashboard_hook`) as an
`on_stage_complete` hook and add an `auto_dashboard:` block (at minimum
`cluster:`) to the calchome's `dashboard.yaml`.

#### Panels

| default panels                                                               | opt-in (`add:`)                                             |
|------------------------------------------------------------------------------|-------------------------------------------------------------|
| `dataset_growth`, `sampled_energy_volume`, `sampling_parity`, `selection_map` | `eos` (multi-phase E(V) / H(P) / ΔH(P) vs DFT)             |
| `quests_pca`, `resampled_grid`                                               | `steinhardt_expectation` (⟨q_l⟩(T, P) per replica)          |
| `acceptance_rates`, `step_sizes`, `adaptation_acceptance`, `re_swap_rates`   | `rdf_expectation` (reduced ⟨g(r)⟩(T, P))                     |
| `ns_energy_trace`, `ns_thermodynamics`                                       | `phase_grid` (relaxed space group of the most likely sample per (T, P)) |
| `neuralil_parity`, `model_parity`, training curves                           | `atomic_envs`, `sampled_ns_energy`                           |

`--dry-run` lists the exact names on a given run. To add a panel, register it
in its own module under `dashboard/panels/` and, if it should be a default,
add it to `panel_specs._DEFAULT_ORDER`.

## Tests

The dashboard side runs without a cluster. Synthetic run directories come from
the `make_calchome` fixture in `test/conftest.py`.

```bash
pytest                 # everything installed
pytest -m local        # dashboard side only
pytest -m integration  # run side (self-skips without remote_handler/jaxrens)
```

Formatting: black + isort, line length 79 (pre-commit).
