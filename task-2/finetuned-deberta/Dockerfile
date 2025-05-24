FROM webis/touche25-ad-detection:0.0.1

ADD predict.py /

RUN python3 -c 'from transformers import AutoTokenizer, AutoModelForSequenceClassification; AutoTokenizer.from_pretrained("FelineGoon/ad-classification-deberta"); AutoModelForSequenceClassification.from_pretrained("FelineGoon/ad-classification-deberta");'

ENV PYTHONPATH=/

ENTRYPOINT ["python3", "/predict.py"]