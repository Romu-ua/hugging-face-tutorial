import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

sequence = "I've been waiting for a HuggingFace course my whole life."

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)
#input_ids = torch.tensor(ids) これを修正

# This line will fail.
#model(input_ids)

#print(input_ids)
"""
tensor([ 1045,  1005,  2310,  2042,  3403,  2005,  1037, 17662, 12172,  2607,
         2026,  2878,  2166,  1012])

1次元のベクトル
AutoModelForSequenceClassificationは[batch_size, seq_len]のテンソルを期待している
"""

input_ids = torch.tensor([ids])  # ← ここが重要
print("Input IDs:", input_ids)

output = model(input_ids)
print("Logits:", output.logits)

