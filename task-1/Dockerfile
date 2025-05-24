FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ADD requirements.txt /
RUN pip3 install --no-cache -r /requirements.txt

RUN apt-get update && apt-get install -y build-essential

RUN pip3 install sentence-transformers

#ENV HF_HUB_OFFLINE=1

ADD generate.py /

ENTRYPOINT ["python3", "/generate.py"]

