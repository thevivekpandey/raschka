import torch.nn as nn
from attention3 import MultiHeadAttention
from dummy_gpt import LayerNorm, FeedForward

class TransformerBlock(nn.Module):
   def __init__(self, cfg):
      super().__init__()
      self.att = MultiHeadAttention(
                    cfg["emb_dim"],
                    cfg["emb_dim"],
                    cfg["context_length"],
                    cfg["drop_rate"],
                    cfg["n_heads"],
                    qkv_bias=cfg["qkv_bias"])
      self.norm1 = LayerNorm(cfg["emb_dim"])
      self.norm2 = LayerNorm(cfg["emb_dim"])
      self.ff = FeedForward(cfg["emb_dim"])
      self.drop = nn.Dropout(cfg["drop_rate"])
      
   def forward(self, x):
      shortcut = x
      x = self.norm1(x)
      x = self.att(x)
      x = self.drop(x)
      x = x + shortcut

      shortcut = x
      x = self.norm2(x)
      x = self.ff(x)
      x = self.drop(x)
      x = x + shortcut
      return x
