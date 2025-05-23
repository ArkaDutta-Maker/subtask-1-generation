FROM webis/advertisement-detection-naive-bayes:0.0.1-dev

ADD generate.py /
ADD requirements.txt /requirements.txt

RUN pip3 install -r /requirements.txt
ENTRYPOINT ["python3", "/generate.py"]
