from gpt_download import download_and_load_gpt2
from gpt import GPTModel
from gpt_download import load_weights_into_gpt
from chapter_07a import format_input
CONFIG = {
   "vocab_size": 50257,
   "context_length": 1024,
   "drop_rate": 0.0,
   "qkv_bias": True,
   "emb_dim": 1024,
   "n_layers": 24,
   "n_heads": 16
}

model_size = "355M"

settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

model = GPTModel(CONFIG)
load_weights_into_gpt(model, params)
#model.to("cuda")
model.eval()

torch.manual_seed(123)
input_text = 
