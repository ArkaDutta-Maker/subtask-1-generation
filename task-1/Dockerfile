FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

# copy your app
ADD generate.py /
ADD requirements.txt /requirements.txt

# update, install pip, clean up
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3-pip && \
    rm -rf /var/lib/apt/lists/*

# install Python deps
RUN pip3 install --break-system-packages --no-cache-dir -r /requirements.txt

ENTRYPOINT ["python3", "/generate.py"]
