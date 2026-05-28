import torch

vocab = {
   "closer": 0,
   "every": 1,
   "effort": 2,
   "forward": 3,
   "inches": 4,
   "moves": 5,
   "pizza": 6,
   "toward": 7,
   "you": 8
}

inverse_vocab = {v: k for k, v in vocab.items()}

next_token_logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])

def print_sampled_token(probas):
   torch.manual_seed(123)
   sample = [torch.multinomial(probas, num_samples=1).item()
             for i in range(1_000)]
   sample_ids = torch.bincount(torch.tensor(sample))
   for i, freq in enumerate(sample_ids):
      print(f"{freq} x {inverse_vocab[i]}")

def softmax_with_temperature(logits, T):
   scaled_logits = logits / T
   return torch.softmax(scaled_logits, dim=0)

Ts = [0.1, 1, 5]
scaled_probas = [softmax_with_temperature(next_token_logits, t) for t in Ts]
x = torch.arange(len(vocab))

print_sampled_token(torch.softmax(next_token_logits, dim=0))

print(torch.topk(next_token_logits, 3))

top_logits, top_pos = torch.topk(next_token_logits, 3)
new_logits = torch.where(
      condition=next_token_logits < top_logits[-1],
      input=torch.tensor(float('-inf')),
      other=next_token_logits)
print(new_logits)
