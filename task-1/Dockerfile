FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

ADD generate.py /
ADD requirements.txt /requirements.txt

RUN apt-get install python3-pip

RUN pip3 install -r /requirements.txt

ENTRYPOINT ["python3", "/generate.py"]
