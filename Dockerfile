# Verification image for jaxrens_active_learning. Installs the package with
# its git deps and imports the main entry points -- the same "install IS the
# check" probe CI runs (.github/workflows/ci.yml). Useful for reproducing the
# CI install paths locally before pushing, or for handing a self-contained
# environment to someone without the sibling checkouts.
#
# The git deps (alviz, remote_handler, jaxrens) are public HTTPS URLs in
# pyproject.toml, so the build needs no SSH key or token.
#
# Targets (mirror the two CI jobs):
#   verify -- (default) fresh `pip install`, resolves the newest versions
#             pyproject.toml allows. Catches upstream breakage.
#   locked -- `uv sync --frozen` from uv.lock: the exact pinned environment,
#             including the pinned commits of the git-sourced siblings.
#
#     docker build -t jaxrens_al:verify .
#     docker build --target locked -t jaxrens_al:locked .
#
# Override the extras installed (comma-separated, either target):
#
#     docker build --build-arg EXTRAS=dev,run,refdb -t jaxrens_al:verify .
#
# Note: .git is excluded from the build context, so setuptools-scm reports
# its fallback version (0.0.0) inside the image.

ARG PYTHON_VERSION=3.13

# --- base: interpreter (python:X, not -slim: ships git + compilers for the
# git-sourced deps), sources, tests and scripts/docker_probe.py -------------
FROM python:${PYTHON_VERSION} AS base

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/jaxrens_al
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY test/ ./test/

CMD ["pytest", "-ra"]

# --- locked: exact environment from uv.lock ---------------------------------
FROM base AS locked
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
COPY uv.lock ./
# Install into the system interpreter (no .venv), non-editable, no cache.
ENV UV_PROJECT_ENVIRONMENT=/usr/local \
    UV_NO_CACHE=1
ARG EXTRAS=all
# --frozen: install exactly what uv.lock says; fails if the lock lacks an
# extra rather than silently re-resolving.
RUN set -e; args=""; \
    for e in $(echo "$EXTRAS" | tr ',' ' '); do args="$args --extra $e"; done; \
    uv sync --frozen --no-editable $args
RUN python scripts/docker_probe.py
RUN jaxrens-al --help > /dev/null && echo "jaxrens-al CLI OK"

# --- verify (default): fresh pip resolve, as the CI `test` job does ---------
FROM base AS verify
ARG EXTRAS=dev,run
RUN pip install --no-cache-dir ".[${EXTRAS}]"
RUN python scripts/docker_probe.py
RUN jaxrens-al --help > /dev/null && echo "jaxrens-al CLI OK"
