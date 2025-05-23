FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

ADD generate.py /

RUN pip3 install pip3-autoremove && \
    pip3-autoremove torch torchvision torchaudio -y && \
    pip3 install torch torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu121 && \
    pip3 install unsloth && \
    pip3 install -U langchain-community faiss-cpu


ENTRYPOINT ["python3", "/generate.py"]
