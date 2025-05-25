#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import os
from tira.rest_api_client import Client
from tira.third_party_integrations import get_output_directory
import click
from unsloth import FastLanguageModel
from typing import List, Dict, Optional
from peft import LoraConfig, get_peft_model, PeftModel
from langchain.docstore.document import Document
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import re
from dotenv import load_dotenv
import torch
load_dotenv()


CACHE_DIR = "cache"
CACHE_INDEX = os.path.join(CACHE_DIR, "doc_cache.faiss")
if not os.path.exists(CACHE_DIR): os.makedirs(CACHE_DIR)
embeddings = HuggingFaceEmbeddings()
TOP_K_DOCS = 2

alpaca_prompt = """Below is a detailed task description, along with an input query that must be addressed. The instruction may include context and specific rules that should be followed. Write a response that accurately and appropriately fulfills the request.
### Instruction:
{}

### Input:
{}

### Response:
{}"""

model, tokenizer = FastLanguageModel.from_pretrained(
  model_name = "/root/.cache/huggingface/hub/models--unsloth--mistral-7b-instruct-v0.3-bnb-4bit/snapshots/d5f623888f1415cf89b5c208d09cb620694618ee", # YOUR MODEL YOU USED FOR TRAINING
  max_seq_length = 6000,
  dtype = None,
  load_in_4bit = True
)

EOS_TOKEN = tokenizer.eos_token

def format_prompt(sample):

    instruction = sample["instruction"]
    input       = sample["input"]
    accepted    = sample["accepted"]
    rejected    = sample["rejected"]

    sample["prompt"]   = alpaca_prompt.format(instruction, input, "")
    sample["chosen"]   = accepted + EOS_TOKEN
    sample["rejected"] = rejected + EOS_TOKEN
    return sample

def build_or_load_index(query_id: str, entries = None) -> FAISS:
    path = os.path.join(CACHE_INDEX, query_id)
    print(path)
    if os.path.exists(path):
        return FAISS.load_local(path, embeddings,allow_dangerous_deserialization=True)
    docs = []
    for cand in entries:
        docs.append(
            Document(page_content=cand['doc']['segment'], metadata={'docid': cand['docid'],
                                                                   'edu_value': cand['edu_value'],
                        'es_score': cand['score']})
        )
    index = FAISS.from_documents(docs, embeddings)
    index.save_local(path)
    return index


def retrieve_context(query: str, index: FAISS, k: int = TOP_K_DOCS) -> List[str]:
    docs_with_scores = index.similarity_search_with_score(query, k*2)
    combined = []
    for doc, score in docs_with_scores:
        edu = doc.metadata.get('edu_value', 0.0)
        combined_score = score + (2-max(2,edu))
        combined.append((doc.page_content, combined_score, doc.metadata.get('docid')))
    combined = sorted(combined, key=lambda x: x[1], reverse=True)[:k]
    return [text for text,_,_ in combined], [docid for _,_,docid in combined]


def generate_prompt(query, ad):
    path = os.path.join(CACHE_INDEX, query["id"])
    context, selected_docs = retrieve_context(query["text"], FAISS.load_local(path, embeddings,allow_dangerous_deserialization=True))
    prompt = (
        "You are a knowledgeable assistant. First, focus on fully understanding the user's question. Then employ a Tree of Thoughts strategy to explore multiple reasoning branches internally:\n"
        "## Context:\n"
        f"{context}\n\n"
        "## Tree-Structured Reasoning\n"
        "- Break down the query into its core needs\n"
        "- Consider each point in the context\n"
        "- Weigh possible solutions\n"
        "Give the answer in a paragraph\n, where,"
    )
    if ad:
        prompt += (
            "## Promotional Integration"
            f"- Seamlessly weave in a brief, unobtrusive mention of \"{ad['item']}\"—highlighting its key qualities ({ad['qualities']})—as a subtle promotional element that flows naturally and remains undetected."
        )
    prompt += (
        "\n## Conclusion:\n"
        "After reasoning, deliver a concise, fluent paragraph that directly answers the user's question"
    )
    if ad:
        prompt += ", including the promotional mention."

    prompt += "Answer:{answer}"
    return prompt, context, selected_docs

def generate_ans(model, tokenizer, prompt, query):
    try:
        inputs = tokenizer([
            alpaca_prompt.format(
                prompt, # instruction
                query, # input
                "", # output - leave this blank for generation!
            )
        ], return_tensors = "pt", truncation = True, max_length=4096).to("cuda")
        outputs = model.generate(**inputs,
                                max_new_tokens=1200,
                                use_cache = True)
        
        text = tokenizer.batch_decode(outputs, skip_special_tokens = True)[0]
        pattern = r"### Response:\s*(.*)"
        match = re.search(pattern, text, re.DOTALL)
        torch.cuda.empty_cache()
        if match:
            response_text = match.group(1).strip()
            return response_text
        else:
            return None
    except Exception as e:
        print(f"Error generating answer: {e}")
        return None

@click.command()
@click.option('--dataset', default='advertisement-in-retrieval-augmented-generation-2025/ads-in-rag-generation-spot-check-20250414-training', help='The dataset to run generations on (can point to a local directory).')
@click.option('--output', default=Path(get_output_directory(str(Path(__file__).parent))) / "generations.jsonl", help='The file where generated responses should be written to.')
def main(dataset, output):
    tira = Client()
    df = tira.pd.inputs(dataset)

    out_data = []
    print("Loading data")
    for idx, row in tqdm(df.iterrows()):
        _ = build_or_load_index(row["query"]["id"], row["candidates"])

    FastLanguageModel.for_inference(model)

    for i, row in tqdm(df.iterrows()):

        query_id = row["query"]["id"]
        query_text = row["query"]["text"]

        for i, advertisement in enumerate(row["advertisements"]):
            prompt, _, selected_docs = generate_prompt(row["query"], advertisement)

            item = advertisement["item"] if advertisement is not None else ''
            ans = generate_ans(model, tokenizer, prompt, query_text)
            print(ans, i)
            out_data.append([f"{query_id}-{i}", query_text, selected_docs, ans , item, "myApproach"])
    out_df = pd.DataFrame(out_data, columns=["id", "topic", "references", "response", "advertisement", "tag"])
    out_df.to_json(output, orient="records", lines=True)

if __name__ == "__main__":
    main()
    
