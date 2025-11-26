from transformers import pipeline

classifier = pipeline("zero-shot-classification")
#print(classifier(
#    "This is a course about the Transformers library",
#    candidate_labels=["education", "politics", "business"],
#))

"""
Sentence-BERTみたいな埋め込み類似度ではなくて、
MNLI方式（HuggingFace pipeline の標準）を使っている by gpt-5.1
"""
 
# try

print(classifier(
    "お腹減った。カフェ行こ。",
    candidate_labels=["家にいる", "外出する"],
))

"""
英語のモデルに日本語は無理だった。
NLIモデルは、
Premise: "お腹減った。カフェ行こ。"
Hypothesis: "This text is about 家にいる."
Hypothesis: "This text is about 外出する."
みないな文を内部で作っているので、日本語対応のモデルを使うべき。
"""
