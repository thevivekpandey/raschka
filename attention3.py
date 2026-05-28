import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
   def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
      super().__init__()
      assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"

      self.d_out = d_out
      self.num_heads = num_heads
      self.head_dim = d_out // num_heads
      self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
      self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
      self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

      self.out_proj = nn.Linear(d_out, d_out)
      self.dropout = nn.Dropout(dropout)
      self.register_buffer(
         "mask",
         torch.triu(torch.ones(context_length, context_length), diagonal=1)
      )

   def forward(self, x):
      b, num_tokens, d_in = x.shape
      key = self.W_key(x)    
      query = self.W_query(x)
      value = self.W_value(x)

      keys    = key.view(b, num_tokens, self.num_heads, self.head_dim)
      queries = query.view(b, num_tokens, self.num_heads, self.head_dim)
      values  = value.view(b, num_tokens, self.num_heads, self.head_dim)

      keys    = keys.transpose(1, 2)
      queries = queries.transpose(1, 2)
      values  = values.transpose(1, 2)

      attn_scores = queries @ keys.transpose(2, 3)
      attn_scores.masked_fill_(
         self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
      attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)
      attn_weights = self.dropout(attn_weights)

      context_vec = (attn_weights @ values).transpose(1, 2)
      context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
      context_vec = self.out_proj(context_vec)
      return context_vec

#inputs = torch.tensor(
#   [[0.43, 0.15, 0.89],
#    [0.55, 0.87, 0.66],
#    [0.57, 0.85, 0.64],
#    [0.22, 0.58, 0.33],
#    [0.77, 0.25, 0.10],
#    [0.05, 0.80, 0.55]]
#)
#
#torch.manual_seed(123)
#batch = torch.stack((inputs, inputs), dim=0)
#
#context_length = batch.shape[1]
#d_in = 3
#d_out = 2
#num_heads = 2
#mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads)
#context_vecs = mha(batch)
#print(context_vecs)
#print(f"context_vecs.shape = {context_vecs.shape}")
