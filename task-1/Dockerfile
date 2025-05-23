FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

# copy application code
ADD generate.py /
ADD requirements.txt /requirements.txt

# install pip (with update & cleanup to reduce image size)
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3-pip
    
# install Python dependencies (no cache)
RUN pip3 install --no-cache-dir -r /requirements.txt

ENTRYPOINT ["python3", "/generate.py"]