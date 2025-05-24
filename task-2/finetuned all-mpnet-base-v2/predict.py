#!/usr/bin/env python3
from pathlib import Path
from model_utils import SBertModel

from tira.rest_api_client import Client
from tira.third_party_integrations import get_output_directory
import click

@click.command()
@click.option('--dataset', default='ads-in-rag-task-2-classification-spot-check', help='The dataset to run predictions on (can point to a local directory).')
@click.option('--output', default=Path(get_output_directory(str(Path(__file__).parent))) / "predictions.jsonl", help='The file where predictions should be written to.')
def main(dataset, output):
    # Load the data
    tira = Client()
    df = tira.pd.inputs(dataset)

    huggingface_model_name = "tintinhaddock/Finetuned_mpnet_v2"

    # Load the model and make predictions
    model = SBertModel(model_name=huggingface_model_name, input_run=df)
    predictions = model.make_predictions()
    predictions['tag'] = ['JUNLP-mpnetv2-finetuned'] * len(predictions.index)

    # Save the predictions
    predictions.to_json(output, orient='records', lines=True)


if __name__ == "__main__":
    main()
    