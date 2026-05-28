import torch

inputs = torch.tensor(
   [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66],
    [0.57, 0.85, 0.64],
    [0.22, 0.58, 0.33],
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
)

#Attention without weights
query = inputs[1]
attn_scores_2 = torch.empty(inputs.shape[0])

for i, x_i in enumerate(inputs):
   attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2)

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print(attn_weights_2)

context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
   context_vec_2 += attn_weights_2[i] * inputs[i]

print(inputs.shape)
print(inputs.T.shape)
attn_scores = inputs @ inputs.T
attn_weights = torch.softmax(attn_scores, dim=-1)
print(attn_scores)
print(attn_weights)

#Attention with weights

d_in, d_out = inputs.shape[1], 2
torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

print(W_query)

x_2 = inputs[1]
query_2 = x_2 @ W_query
keys = inputs @ W_key

attn_scores = torch.empty(inputs.shape[0])
for i, x_i in enumerate(keys):
   attn_scores[i] = torch.dot(query_2, keys[i])
d_k = keys.shape[-1]
print(f"d_k = {d_k}")
print(attn_scores)
attn_weights = torch.softmax(attn_scores / d_k ** 0.5, dim=0)

print(attn_weights)
