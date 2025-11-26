# データの前処理

import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Same as before
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
sequences = [
    "I've been waiting for a HuggingFace course my whole life.",
    "This course is amazing!",
]
batch = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")

"""
truncationは長すぎる文章をモデルの許容量に合わせて切り詰める
return_tensors="pt"は出力をPyTorchのテンソル(torch.Tensor)で返してという指定
"""
#print(batch)
"""
どのtensoerもtorch.Size([batch_size, seq_len])のtorch.Tensorになっていて、
output = model(**model)
と渡せるので便利。

{
'input_ids': tensor([
            [  101,  1045,  1005,  2310,  2042,  3403,  2005,  1037, 17662, 12172, 2607,  2026,  2878,  2166,  1012,   102],
            [  101,  2023,  2607,  2003,  6429,   999,   102,     0,     0,     0,     0,     0,     0,     0,     0,     0]]), 
'token_type_ids': tensor([
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]), 
'attention_mask': tensor([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
}
"""


# This is new
# labelキーにどちらも正解ラベルとする
# キーはlabelsである必要
batch["labels"] = torch.tensor([1, 1])

# AdamWを使って、modelを１ステップ学習させるコード
optimizer = AdamW(model.parameters())
loss = model(**batch).loss      # 入力+ラベル 渡して損失を計算
loss.backward()                 # その損失に基づいて勾配を計算
optimizer.step()                # 勾配に従ってモデルのパラメータを更新


# == hugからデータセットを読み込む == 
from datasets import load_dataset

raw_datasets = load_dataset("glue", "mrpc")     # micorft research paraphrase corpusというサブセットを読み込んでいる
print(raw_datasets)

"""
DatasetDict({
    train: Dataset({
        features: ['sentence1', 'sentence2', 'label', 'idx'],
        num_rows: 3668
    })
    validation: Dataset({
        features: ['sentence1', 'sentence2', 'label', 'idx'],
        num_rows: 408
    })
    test: Dataset({
        features: ['sentence1', 'sentence2', 'label', 'idx'],
        num_rows: 1725
    })
})
DatasetDictというtrain,valid, testデータセットがある。
"""

# trainデータセットの0にアクセス
raw_train_dataset = raw_datasets["train"]
print(raw_train_dataset[0])
"""
{'sentence1': 'Amrozi accused his brother , whom he called " the witness " , of deliberately distorting his evidence .',
 'sentence2': 'Referring to him as only " the witness " , Amrozi accused his brother of deliberately distorting his evidence .', 
 'label': 1, 
 'idx': 0}
"""

# ラベルが何に対応しているのかを知るには .featureにアクセスする
print(raw_train_dataset.features)
"""
{'sentence1': Value('string'), 
'sentence2': Value('string'), 
'label': ClassLabel(names=['not_equivalent', 'equivalent']), 
'idx': Value('int32')}

内容が同じsentenceなのでlabelは1
"""

# try it out
print(raw_train_dataset[15])
print(raw_datasets["validation"][87])
"""
{'sentence1': 'Rudder was most recently senior vice president for the Developer & Platform Evangelism Business .', 
'sentence2': 'Senior Vice President Eric Rudder , formerly head of the Developer and Platform Evangelism unit , will lead the new entity .', 
'label': 0, 
'idx': 16}

{'sentence1': 'However , EPA officials would not confirm the 20 percent figure .', 
'sentence2': 'Only in the past few weeks have officials settled on the 20 percent figure .', 
'label': 0, 
'idx': 812}
"""


# == データセットの前処理 == 
from transformers import AutoTokenizer

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
#tokenized_sentences_1 = tokenizer(raw_datasets["train"]["sentence1"])
#tokenized_sentences_2 = tokenizer(raw_datasets["train"]["sentence2"])

# これはバラバラにtoken化しているので、文ペア分類には使えない
inputs = tokenizer("This is the first sentence.", "This is the second one.")
#print(inputs)
"""
{'input_ids': [101, 2023, 2003, 1996, 2034, 6251, 1012, 102, 2023, 2003, 1996, 2117, 2028, 1012, 102], 
'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], 
'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
"""

#print(raw_datasets["train"]["sentence1"])
#tokenized_dataset = tokenizer(
#    list(raw_datasets["train"]["sentence1"]),
#    list(raw_datasets["train"]["sentence2"]),
#    padding=True,
#    truncation=True,
#)

def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)

tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
print(tokenized_datasets)


