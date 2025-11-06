# predict.py
import argparse
import torch
from transformers import pipeline, DistilBertTokenizerFast, DistilBertForSequenceClassification

def main(model_dir, text):
    device = 0 if torch.cuda.is_available() else -1
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device, return_all_scores=False)
    out = pipe(text)[0]
    print(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="./nlp-aat-demo", help="Path to saved model/tokenizer")
    parser.add_argument("--text", required=True, help="Text to classify")
    args = parser.parse_args()
    main(args.model_dir, args.text)
