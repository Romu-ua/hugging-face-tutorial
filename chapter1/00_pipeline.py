from transformers import pipeline

classifier = pipeline("sentiment-analysis")
print(classifier("I've been waiting for a HuggingFace course my whole life."))

print(classifier(["I've been waiting for a HuggingFace course my whole life.", "I hate this so much!"]))


"""
pipeline

単純な呼び出し
>> pipe = pipeline("text-classification")
>> pipe("This restaurant is awesome")
[{'label': 'POSITIVE', 'score': 0.9998743534088135}]

もし、hugging face hubから特定のモデルを使用するときは、タスクの指定はいらない
pipe = pipeline(model="FacebookAI/roberta-large-mnli")
pipe("This restaurant is awesome")
[{'label': 'NEUTRAL', 'score': 0.7313136458396912}]

"""