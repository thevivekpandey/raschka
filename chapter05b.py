from gpt_download import download_and_load_gpt2
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
from gpt import GPT_CONFIG_124M, GPTModel
import numpy as np
import torch
import tiktoken

def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
   for _ in range(max_new_tokens):
      idx_cond = idx[:, -context_size:] 
      with torch.no_grad():
         logits = model(idx_cond)
      logits = logits[:, -1, :]
      
      if top_k is not None:
         top_logits, _ = torch.topk(logits, top_k)
         logits = torch.where(
                          condition=logits < top_logits[:,-1],
                          input=torch.tensor(float('-inf')).to(logits.device),
                          other=logits)
      
      if temperature > 0.0:
          logits = logits / temperature
          probs = torch.softmax(logits, dim=-1)
          idx_next = torch.multinomial(probs, num_samples=1)
      else:
          idx_next = torch.argmax(logits, dim=-1, keepdim=True)
      if idx_next == eos_id:
          break
      idx = torch.cat((idx, idx_next), dim=1)
   return idx
          

def text_to_token_ids(text, tokenizer):
   encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
   encoded_tensor = torch.tensor(encoded).unsqueeze(0)
   return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
   flat = token_ids.squeeze(0)
   return tokenizer.decode(flat.tolist())

def assign(left, right):
   if left.shape != right.shape:
      raise ValueError(f"Shape mismatch. Left: {left.shape}, right: {right.shape}")
   return torch.nn.Parameter(torch.tensor(right))

model_config = {"emb_dim": 768, "n_layers": 12, "n_heads": 12, "qkv_bias": True}

NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(model_config)

NEW_CONFIG.update({"context_length": 1024})

print(NEW_CONFIG)
gpt = GPTModel(NEW_CONFIG)
gpt.eval()

def load_weights_into_gpt(gpt, params):
   gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
   gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

   for b in range(len(params["blocks"])):
      q_w, k_w, v_w = np.split((params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
      gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
      gpt.trf_blocks[b].att.W_key.weight   = assign(gpt.trf_blocks[b].att.W_key.weight,   k_w.T)
      gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)
      
      q_b, k_b, v_b = np.split((params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
      gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b.T)
      gpt.trf_blocks[b].att.W_key.bias   = assign(gpt.trf_blocks[b].att.W_key.bias,   k_b.T)
      gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b.T)

      gpt.trf_blocks[b].att.out_proj.weight = assign(gpt.trf_blocks[b].att.out_proj.weight,
                                                     params["blocks"][b]["attn"]["c_proj"]["w"].T)
      gpt.trf_blocks[b].att.out_proj.bias = assign(gpt.trf_blocks[b].att.out_proj.bias,
                                                     params["blocks"][b]["attn"]["c_proj"]["b"].T)

      gpt.trf_blocks[b].ff.layers[0].weight = assign(gpt.trf_blocks[b].ff.layers[0].weight,
                                                     params["blocks"][b]["mlp"]["c_fc"]["w"].T)
      gpt.trf_blocks[b].ff.layers[0].bias = assign(gpt.trf_blocks[b].ff.layers[0].bias,
                                                     params["blocks"][b]["mlp"]["c_fc"]["b"])
      gpt.trf_blocks[b].ff.layers[2].weight = assign(gpt.trf_blocks[b].ff.layers[2].weight,
                                                     params["blocks"][b]["mlp"]["c_proj"]["w"].T)
      gpt.trf_blocks[b].ff.layers[2].bias = assign(gpt.trf_blocks[b].ff.layers[2].bias,
                                                     params["blocks"][b]["mlp"]["c_proj"]["b"])

      gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale,
                                             params["blocks"][b]["ln_1"]["g"])
      gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift,
                                             params["blocks"][b]["ln_1"]["b"])
      gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale,
                                             params["blocks"][b]["ln_2"]["g"])
      gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift,
                                             params["blocks"][b]["ln_2"]["b"])

      gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
      gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
      gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

device="cpu"
tokenizer = tiktoken.get_encoding("gpt2")
load_weights_into_gpt(gpt, params)
torch.manual_seed(123)
token_ids = generate(
      model=gpt,
      idx=text_to_token_ids("Every effort move you", tokenizer).to(device),
      max_new_tokens=25,
      context_size=NEW_CONFIG["context_length"],
      top_k=50,
      temperature=1.5)
print(f"Output text: \n", token_ids_to_text(token_ids, tokenizer))
