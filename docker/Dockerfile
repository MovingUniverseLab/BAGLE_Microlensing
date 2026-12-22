FROM condaforge/mambaforge:latest

ENV DEBIAN_FRONTEND=noninteractive
ENV CONDA_ENV_NAME=bagle_env
ENV CONDA_DEFAULT_ENV=bagle_env

COPY pyproject.toml /tmp/pyproject.toml

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    gfortran \
    git \
    liblapack-dev \
    libopenblas-dev \
    make \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN PYTHON_VERSION=$(grep 'requires-python' /tmp/pyproject.toml | grep -oE '[0-9]+\.[0-9]+' | head -1) && \
    echo "Using Python version: $PYTHON_VERSION" && \
    mamba create -n "${CONDA_ENV_NAME}" python="${PYTHON_VERSION}" pip=24.3.1 -y && \
    mamba clean -afy

ENV PATH=/opt/conda/envs/${CONDA_ENV_NAME}/bin:/opt/conda/condabin:${PATH}

RUN printf '%s\n' \
    'source /opt/conda/etc/profile.d/conda.sh' \
    'conda activate bagle_env' \
    >> /root/.bashrc && \
    cp /root/.bashrc /root/.bash_profile

SHELL ["conda", "run", "--no-capture-output", "-n", "bagle_env", "/bin/bash", "-c"]

WORKDIR /opt
RUN git clone --depth 1 --branch master https://github.com/JohannesBuchner/MultiNest.git
WORKDIR /opt/MultiNest/build
RUN cmake -DCMAKE_INSTALL_PREFIX=/opt/MultiNest .. && \
    make && \
    make install

ENV LD_LIBRARY_PATH=/opt/MultiNest/lib

WORKDIR /opt/BAGLE_Microlensing
COPY pyproject.toml README.md requirements.txt /opt/BAGLE_Microlensing/
RUN pip install -r requirements.txt
COPY src /opt/BAGLE_Microlensing/src
RUN pip install --no-deps .
RUN pip install ffmpeg-python graphviz ipykernel ipywidgets jupyterlab
RUN python -m ipykernel install --name bagle_env --display-name "Python (bagle_env)"

RUN mamba install -c conda-forge ffmpeg -y && mamba clean -afy
RUN pip install pyLIMA==1.9.8 VBMicrolensing==5.3.3 MulensModel==3.3.1

COPY . /opt/BAGLE_Microlensing

# RUN mkdir -p /data/input /data/output /data/test

COPY docker/test_imports.py /opt/test_imports.py

# Runnable from a read-only image (Apptainer, CVMFS) by any user: BAGLE's
# parallax cache and matplotlib's config go to /tmp, and astropy's download
# cache lives in the image. The smoke test fills that cache with the DE440s
# ephemeris, so runs do not each download it; astropy writes cache entries
# owner-only, so they are opened up to every user.
ENV PARALLAX_CACHE_DIR=/tmp/bagle_parallax_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/opt/cache
RUN mkdir -p "$XDG_CACHE_HOME/astropy" \
    && python /opt/test_imports.py \
    && chmod -R a+rX "$XDG_CACHE_HOME" \
    && rm -rf "$PARALLAX_CACHE_DIR" "$MPLCONFIGDIR"

WORKDIR /data

EXPOSE 8888
CMD ["/bin/bash"]
