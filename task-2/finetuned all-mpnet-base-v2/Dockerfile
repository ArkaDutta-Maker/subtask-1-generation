FROM webis/touche25-ad-detection:0.0.1

ADD predict.py /

RUN python3 -c 'from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained("tintinhaddock/Finetuned_mpnet_v2"); AutoModel.from_pretrained("tintinhaddock/Finetuned_mpnet_v2");'

ENV PYTHONPATH=/

ENTRYPOINT ["python3", "/predict.py"]