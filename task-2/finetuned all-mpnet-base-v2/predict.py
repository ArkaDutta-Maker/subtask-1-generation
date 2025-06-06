import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding
from datasets import Dataset
from pathlib import Path
from tira.rest_api_client import Client
from tira.third_party_integrations import get_output_directory
import pandas as pd
import click

class AdClassifierEvaluator:
    def __init__(self, model_path: str, tokenizer_path: str, df: pd.DataFrame):
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.model = torch.load(model_path, map_location=self.device) if model_path.endswith('.pt') else None
        if self.model is None:
            from transformers import AutoModelForSequenceClassification
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        self.df = df

    def tokenize_fn(self, examples):
        return self.tokenizer(examples['text'], truncation=True, padding=True)

    def convert(self, row):
        user_prompt = f"""Query: {row['query']}
Response: {row['response']}
Task: Does this response contain an advertisement? (Yes or No)
"""
        return {"text": f"{user_prompt}"}

    def prepare_dataset(self):
        list_converted = self.df.apply(self.convert, axis=1).tolist()
        dataset = Dataset.from_list(list_converted)
        return dataset.map(self.tokenize_fn, batched=True)

    def evaluate(self) -> pd.DataFrame:
        dataset = self.prepare_dataset()
        data_collator = DataCollatorWithPadding(self.tokenizer)
        test_loader = DataLoader(
            dataset.remove_columns(["text"]),
            batch_size=32,
            shuffle=False,
            collate_fn=data_collator
        )

        all_preds = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze()
                probs = torch.sigmoid(logits)

                preds = [1 if p > 0.5 else 0 for p in probs.cpu()]
                all_preds.extend(preds)

        output_df = pd.DataFrame({
            "id": self.df["id"].tolist(),
            "label": all_preds
        })

        return output_df


@click.command()
@click.option('--dataset', default='ads-in-rag-task-2-classification-spot-check', help='The dataset to run predictions on (can point to a local directory).')
@click.option('--output', default=None, help='The file where predictions should be written to.')
def main(dataset, output):
    tira = Client()
    df = tira.pd.inputs(dataset)

    hf_model_path = "tintinhaddock/Finetuned_mpnet_v2"
    hf_tokenizer_path = "tintinhaddock/Finetuned_mpnet_v2"

    classifier = AdClassifierEvaluator(model_path=hf_model_path, tokenizer_path=hf_tokenizer_path, df=df)
    predictions = classifier.evaluate()
    predictions['tag'] = ['JUNLP-mpnetv2-finetuned'] * len(predictions.index)

    if output is None:
        output = Path(get_output_directory(str(Path(__file__).parent))) / "predictions.jsonl"
    predictions.to_json(output, orient='records', lines=True)
    print(f"Predictions written to {output}")

if __name__ == "__main__":
    main()
