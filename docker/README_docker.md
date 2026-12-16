# BAGLE Docker Environment

This directory provides a minimal Docker workflow for running BAGLE in an isolated, reproducible environment without changing the native installation path.

## What It Does

- Builds a Python 3.11 environment from the repo's dependency files
- Builds MultiNest from source before installing `pymultinest`
- Installs BLAS/LAPACK system libraries required by MultiNest
- Installs Python dependencies from `requirements.txt` and BAGLE package metadata from `pyproject.toml`
- Installs the local BAGLE checkout into the container
- Exposes a writable `/data` mount for inputs and outputs
- Exposes port `8888` for optional Jupyter access
- Starts an interactive shell by default
- Uses the `bagle_env` Conda environment as the default runtime environment

## Files

- `Dockerfile`: container build definition
- `docker-compose.yml`: interactive local workflow
- `test_imports.py`: smoke test for the container environment, run at the end of the build
- `../.github/workflows/docker-publish.yml`: builds the image in CI and publishes it to GHCR

## Prebuilt Image

`.github/workflows/docker-publish.yml` builds this image on every pull request and publishes it to the GitHub Container Registry from `main`, `jax_pymc` and `v*` tags:

```bash
docker pull ghcr.io/movinguniverselab/bagle_microlensing:jax_pymc
```

Tags follow the source: `main` and `jax_pymc` for the branches, `1.0.5` and `1.0` for a `v1.0.5` tag, `sha-<commit>` for every published commit, and `latest` for `main`.

The image also runs read-only and as a non-root user, for example under Apptainer or from CVMFS: BAGLE's parallax cache goes to `/tmp`, and the DE440s ephemeris is fetched into the image at build time.

```bash
apptainer exec docker://ghcr.io/movinguniverselab/bagle_microlensing:jax_pymc python /opt/test_imports.py
```

## Build

From the repository root:

```bash
docker build -f docker/Dockerfile -t bagle-in-docker:0.1 .
```

From the `docker/` directory:

```bash
docker build -f Dockerfile -t bagle-in-docker:0.1 ..
```

If you previously built an older image tagged `bagle-in-docker:0.1`, rebuild before testing again so Docker does not reuse the stale image.

## Run

### Option 1: Direct Docker

From the repository root:

```bash
mkdir -p data/input data/output data/test
docker run -it -v "$(pwd)/data:/data" bagle-in-docker:0.1
```

### Option 2: Docker Compose

From the `docker/` directory:

```bash
mkdir -p ../data/input ../data/output ../data/test
docker compose up -d --build
docker exec -it bagle_container /bin/bash
```

If the container already exists, recreate it after a Dockerfile change:

```bash
docker compose down
docker compose up -d --build
```

## JupyterLab

Jupyter support is optional and does not change the default CLI behavior.

From inside the running container:

```bash
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

If you started the service with Docker Compose, port `8888` is already published to the host.

The image also registers the `bagle_env` kernel, which appears in Jupyter as:

```text
Python (bagle_env)
```

## Validate the Environment

Validated directly from the repository root with:

```bash
docker run --rm bagle-in-docker:0.1 python /opt/test_imports.py
```

Inside the container:

```bash
python /opt/test_imports.py
```

Expected output:

```text
Testing BAGLE Docker environment...
Core dependencies imported successfully.
BAGLE imported successfully.
Parallax light curve computed.
Environment test PASSED.
```

## Notes

- Docker support is optional and does not replace the native BAGLE workflow.
- The image is CPU-only and does not include MPI, GPU, or HPC-specific support.
- The container installs the code from the current checkout, so local repo changes are reflected when you rebuild the image.
- Changes to `requirements.txt` and `pyproject.toml` are picked up when you rebuild the image.
- MultiNest is built without MPI support in this MVP by design.
- Interactive shells still start in `bagle_env` via the root shell init files, while the default container command remains `/bin/bash`.
