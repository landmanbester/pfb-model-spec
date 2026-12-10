# Testing, Committing, Docs & CI/CD

Read this when editing `tests/**`, `.github/workflows/**` or `docs/`, when committing, or when
cutting a release.

## 1. Testing
- Tests are **synthetic and self-contained** — no measurement set, no `daskms`/`africanus`. Build
  inputs from hard-coded arrays (see `tests/test_modelspec.py` + `tests/_synth.py`).
- Run with the `full` extra, which carries the scientific stack:
  ```bash
  uv run --extra full pytest -v
  ```
  Plain `uv run pytest` may omit the extra and the modelspec test will fail on `import numpy`.
- `tests/test_roundtrip.py` (hip-cargo's template) discovers every `cli/<cmd>.py` and checks both
  directions: the committed cab is what `generate-cabs` emits, and the committed CLI is what
  `generate-function` emits from that cab, byte for byte. New commands need no change here. If the
  CLI direction fails, regenerate the module from its cab — never hand-fix `cli/*.py`. It also checks
  two contracts: every CLI parameter is a parameter of `<cmd>_core` (the wrapper calls it with
  `**params`), and every cab command is registered in `cli/__init__.py`. If one fails, fix the
  source, not the test. A generated core import whose module or function no longer exists fails;
  the signature check skips only a hand-written wrapper or a core function it cannot follow with
  `ast` (re-exported, aliased or defined conditionally).
- `tests/test_extras.py` (hip-cargo's template) fails if any `full` requirement would install on
  Python 3.10, on any of four platforms: every line must carry `python_version >= '3.11'`.
- The template files set `pytestmark = pytest.mark.unit`. Mark new test files too: an unmarked file
  is silently deselected by `pytest -m unit`.
- `tests/test_spec.py` guards that `SPEC_VERSION` is not behind the package `major.minor`.
- `tests/_genesis.py` and `tests/_spec_0_1.py` are frozen fixtures (the genesis and 0.1 writers)
  and must never be updated to follow the library.
- `tests/test_lightweight_import.py` guards that `import pfb_model_spec` does **not** import
  `modelspec` (keeps the lightweight install intact).

## 2. Committing (read before you commit)
- **Keep the project `.venv` synced** (`uv sync --extra full --group test`) before committing. The
  `generate-cabs` hook (and tbump's cab step) run `uv run --no-sync hip-cargo …`, so they use the
  hip-cargo locked in `uv.lock` from the project `.venv`, whichever venv is active. `--no-sync`
  never installs anything, so a missing or stale `.venv` fails the hook rather than being fixed by
  it. (A bare `hip-cargo` from `PATH` could come from a sibling project's venv, which cannot
  resolve the image and silently strips the `image:` line from a cab.)
- `default_stages: [pre-commit]` makes each hook run once per commit; the commit-msg stage runs only
  the conventional-commit hook.
- **Commit messages must be Conventional Commits.** A `commit-msg` hook (`conventional-pre-commit`)
  enforces it. Allowed types: `feat fix refactor perf docs deps chore ci style test build`.
  After cloning, run `pre-commit install` once — `default_install_hook_types` wires up both the
  `pre-commit` and `commit-msg` stages.
- Don't prefix human commits with `[skip checks]` (reserved for the `update-cabs` bot) and avoid the
  `chore(release):` prefix for ordinary work (it's skipped from the changelog).

## 3. GitHub workflows
- **`ci.yml`** — runs on **pull requests only** (into `main` or a long-lived `dev-*` integration
  branch) plus `workflow_dispatch`; there is no `push` trigger, since a merge is the merge of a PR
  that already passed. A PR into any other branch (e.g. a stacked PR) runs only on demand:
  `gh workflow run ci.yml --ref <branch>`. Do not add a `push` trigger back. A PR is tested against
  its base as of the run, so the ruleset requires branches to be up to date before merging.
  Jobs: `quality` (ruff, lint-only), a `test` matrix and a `lightweight` job. The
  full suite runs on the oldest and newest Python the `full` extra supports (`Tests (3.11)`,
  `Tests (3.14)`) plus `Tests (3.14, arm64)`; `UV_PYTHON` comes from the matrix (otherwise uv
  follows `.python-version`). The x86 jobs install with `uv sync --all-extras --group test` and run
  `uv run --all-extras pytest`; the arm64 job sets `extras: --extra full`, which is what the image
  installs (another extra may have no aarch64 release). `full` is the only extra today, so all three
  test the same set, and the modelspec tests need it.
  **Python 3.10 is lightweight-only**: `Lightweight install (3.10)` installs without extras and runs
  `pfbspec --help`, which imports every `cli/` module; its Python must equal the `requires-python`
  floor. These job names are the required checks on `main` — renaming a job means updating the
  ruleset. setup-uv caches uv's cache directory itself, so the workflows have no `actions/cache` step.
- **`publish.yml`** — on `v*` tags: lint + a `test` job + `uv build` + PyPI trusted publishing
  (environment `pypi`); `publish` needs both `quality` and `test`. The tbump release commit never
  goes through a PR, so this is the only CI run that sees it. The `test` job's Python (`UV_PYTHON`
  and `setup-python`, `3.14`) must equal the newest Python in the `ci.yml` matrix.
- **`publish-container.yml`** — builds/pushes the image to GHCR on `v*` tags and pushes to `main`
  only, never on PRs. The image is multi-arch: amd64 and arm64 build on native runners and push by
  digest, and a `merge` job tags one manifest (failing if an architecture is missing). A shared
  `meta` job computes tags, labels and index annotations once: labels live in each image's config,
  so the per-arch builds set them, and sharing them keeps the `version` label equal to the published
  tag. A per-ref `concurrency` group cancels superseded builds, so `:latest` comes from the newest
  `main` commit.
  Feature-branch images are built on demand by the maintainer
  (`gh workflow run publish-container.yml --ref <branch>`, tag = branch name with `/` → `-`); agents
  never trigger it or change the image tag (see `architecture.md` §6). The image installs from the
  lock (`uv export --locked --extra full` → `uv pip install -r`, then the project with `--no-deps`),
  so every architecture runs the versions CI tested and dependencies move only when `uv.lock` does.
  `--locked` fails the build if `uv.lock` is stale — run `uv lock` after editing dependencies. The
  dependency layer copies only `pyproject.toml`/`uv.lock`, so it stays cached until the lock
  changes. The Dockerfile must also `COPY … LICENSE ./`, because `pyproject.toml` sets
  `license-files = ["LICENSE"]` (newer `uv_build` errors if the license glob matches nothing in the
  build context).
- **`ci.yml`'s `Docs` job** builds the docs exactly as Read the Docs does (`.readthedocs.yaml`):
  Python 3.12, `uv sync --frozen --no-default-groups --group docs --extra full`, then a strict
  `sphinx-build`. It is a separate job because the docs import `utils/` and `core/`, which need the
  `full` extra, and the `quality` job runs Python 3.10. Keep its sync flags equal to `.readthedocs.yaml`'s.
- **`update-cabs.yml`** — on push to `main`, resets the image tag to `latest`, regenerates cabs, and
  pushes a commit tagged `[skip checks]`, which stops this workflow re-triggering on its own push
  (`ci.yml` no longer reads the tag). Requires the `APP_CLIENT_ID`/`APP_PRIVATE_KEY` GitHub App secrets.

## 4. Dependencies (Dependabot)
`.github/dependabot.yml` (hip-cargo's template) opens security updates only: the **`uv`** and
**`github-actions`** entries have `open-pull-requests-limit: 0`, so there are no routine
version-update PRs, while security updates still arrive (they ignore the limit, but need the
repository's Dependabot alerts and security updates settings on), batched by the `*-security`
groups. Don't use `allow` instead: it filters security updates too. There is no `docker` entry, as
Dependabot has no Docker security updates. Review requests come from `CODEOWNERS`, not the
deprecated Dependabot `reviewers` key. Version bumps are done by hand: GitHub Actions when
deprecation warnings show up in the workflow logs.

A security update runs `uv lock --upgrade-package <pkg>==<fixed>`, which pins that version for
every Python in the lock, 3.10 included. When the fix needs 3.11 (filelock 4.3.0), any 3.10
resolution that still needs the package makes the job fail on every run. So a dev tool that 3.10
CI doesn't use carries `python_version >= '3.11'`, as `pre-commit` does: the 3.10 Code Quality
job runs only ruff. The `docs` group carries `python_full_version >= '3.11.5'` for the same
reason (soupsieve 4, via furo → beautifulsoup4, needs 3.11.5). The docs need the `full` extra, so
they never build on 3.10. Without the marker, uv satisfies a pinned soupsieve on old Pythons by
dropping beautifulsoup4 to a 2018 release (#64). Give a new group the marker when one of its
packages' fixes needs a newer Python.

The ruff pre-commit hooks are `local` hooks running `uv run --no-sync ruff`, so they use the ruff
in `uv.lock`; don't switch back to `astral-sh/ruff-pre-commit`, whose `rev` drifts from the lock.

The image's uv is a named `FROM ghcr.io/astral-sh/uv:<tag> AS uv` stage (not
`COPY --from=<image>`), bumped by hand. Keep it no older than the one that writes `uv.lock`:
`uv export --locked` re-checks the lock with it, and an old uv can reject a valid lock. When a uv
bump moves past the `uv_build` cap in `[build-system]` (`<0.14.0`), raise the cap.

## 5. Documentation (Read the Docs)
The site (<https://pfb-model-spec.readthedocs.io>) is a quick read for people, generated, never
written: the home page from `README.md` (repo-relative links pointed at GitHub, by
`docs/readme_page.py`), the command page from the Typer help strings (one table per help panel, by
`docs/command_page.py`), the Python reference for `utils/` and `core/` from docstrings (Parameters,
Variables, Raises and Returns as tables, by `docs/field_tables.py`) and the glossary from `GLOSSARY.md`
(one table per section, without the `_Avoid_` lines, by `docs/glossary_page.py`). `docs/conf.py`'s
`include_patterns` builds only those pages, so `docs/agents/` and any future agent record stay out of
the site; the generated pages are gitignored. `tests/test_docs_generators.py` pins
the generators' edge cases.

After changing a docstring, a help string, the README or the glossary, build it as CI does (a warning fails):

```bash
uv sync --extra full --group docs
uv run --extra full --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

To preview while editing, serve it with live reload on <http://127.0.0.1:8000>. Each build rewrites the
generated pages, so they are ignored (paths relative to the repo root) or the server rebuilds forever:

```bash
uv run --extra full --group docs --with sphinx-autobuild sphinx-autobuild docs docs/_build/html \
  --watch src --watch README.md --watch GLOSSARY.md \
  --ignore docs/readme.md --ignore docs/glossary.md --ignore docs/reference/command.md \
  --re-ignore __pycache__
```

Fix a warning at its source (the docstring or help string), not in a page. The build also writes
`llms.txt` and `llms-full.txt`, the whole site as Markdown for agents.

## 6. Releases
```bash
uv run tbump <version>      # e.g. uv run tbump 0.0.1
```
`tbump` (via `uv run`, so hooks resolve the image) bumps `pyproject.toml` + `__init__.py`,
regenerates the changelog (`git-cliff` → `CHANGELOG.md` per `cliff.toml`), rewrites the image tag to
the version, regenerates cabs, commits, tags `v<version>`, and pushes; the tag triggers
`publish.yml` and `publish-container.yml`.

`tbump` to a new minor version fails CI until a spec step (possibly a no-op) is added to
`utils/spec.py`; schema changes ship only in a new minor release.

**Release ordering:** after merging a PR to `main`, let `update-cabs.yml` finish (it pushes a
`[skip checks]` commit), then `git checkout main && git pull` and confirm a clean tree **before**
running `tbump` — otherwise tbump's push is rejected as non-fast-forward. Verify the PyPI trusted
publisher matches workflow `publish.yml` + environment `pypi`, and that the `update-cabs` GitHub App
secrets exist.
