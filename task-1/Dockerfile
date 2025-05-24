FROM nvidia/cuda:12.1.0-base-ubuntu22.04

# 1. Set up TORCH cache and Conda paths
ENV TORCH_HOME=/root/.cache/torch \
    CONDA_DIR=/opt/conda \
    PATH=$CONDA_DIR/bin:$CONDA_DIR/envs/unsloth_env/bin:$PATH

# 2. Add your entry script and requirements
ADD generate.py /
ADD requirements.txt /requirements.txt

# 3. Install system deps + Miniconda in one layer
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      wget bzip2 ca-certificates git build-essential python3.10-dev libssl-dev && \
    wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
      -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p $CONDA_DIR && \
    rm /tmp/miniconda.sh && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# 4. Create & populate 'unsloth_env' Conda environment
RUN conda create -y -n unsloth_env python=3.10 && \
    conda install -n unsloth_env -y \
      -c pytorch -c nvidia -c xformers \
      pytorch pytorch-cuda=12.1 xformers && \
    conda clean -afy

# 5. Install Python packages inside unsloth_env
RUN conda run -n unsloth_env pip install --upgrade pip setuptools wheel && \
    conda run -n unsloth_env pip install \
      "unsloth[colab-new]@git+https://github.com/unslothai/unsloth.git" \
      matplotlib trl peft accelerate bitsandbytes autoawq langchain-community && \
    conda run -n unsloth_env pip install --no-cache-dir -r /requirements.txt

# 6. Entrypoint: run your generate.py under the Conda env
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "unsloth_env", "python", "/generate.py"]
