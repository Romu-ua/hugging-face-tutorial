from transformers import BertConfig, BertModel

config = BertConfig()
model = BertModel(config) # Model is randomly initialized

print(config)
"""
BertConfig {
  "attention_probs_dropout_prob": 0.1,
  "classifier_dropout": null,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "hidden_size": 768,
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "layer_norm_eps": 1e-12,
  "max_position_embeddings": 512,
  "model_type": "bert",
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "pad_token_id": 0,
  "position_embedding_type": "absolute",
  "transformers_version": "4.57.1",
  "type_vocab_size": 2,
  "use_cache": true,
  "vocab_size": 30522
}
"""

# randomly initializedされたモデルを学習するのは無駄な努力なので、学習済みモデルを使う
from transformers import BertModel

# AutoModel + checkpointに依存しないコードである。
# この方法を優先する。
model = BertModel.from_pretrained("bert-base-cased")

# 保存方法
model.save_pretrained("directory_on_my_computer")
