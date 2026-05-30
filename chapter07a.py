import json
import os
from functools import partial
import urllib.request
from torch.utils.data import Dataset
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
from gpt_download import download_and_load_gpt2
from gpt import GPTModel
from gpt_download import load_weights_into_gpt
from chapter05 import calc_loss_loader, train_model_simple
import time
from tqdm import tqdm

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
          
class InstructionDataset(Dataset):
   def __init__(self, data, tokenizer):
      self.data = data
      self.encoded_texts = []
      for entry in data:
         instruction_plus_input = format_input(entry)
         response_text = f"\n\n### Response:\n{entry['output']}"
         full_text = instruction_plus_input + response_text
         self.encoded_texts.append(tokenizer.encode(full_text))

   def __getitem__(self, idx):
      return self.encoded_texts[idx]

   def __len__(self):
      return len(self.data)
   
def download_and_load_file(file_path, url):
   if not os.path.exists(file_path):
      with urllib.request.urlopen(url) as response:
         text_data = response.read().decode("utf-8")
      with open(file_path, "w", encoding="utf-8") as file:
         file.write(text_data)
   with open(file_path, "r") as file:
      data = json.load(file)
   return data

def format_input(entry):
   instruction_text = (
      f"Below is an instruction that describes a task. "
      f"Write a response that appropriately completes the request."
      f"\n\n### Instruction:\n{entry['instruction']}"
   )
   input_text = (
      f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
   )
   return instruction_text + input_text

def custom_collate_draft_1(batch, pad_token_id=50256, device="cpu"):
   batch_max_length = max(len(item) + 1 for item in batch)
   inputs_lst = []

   for item in batch:
      new_item = item.copy()
      new_item += [pad_token_id]

      padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
      inputs = torch.tensor(padded[:-1])
      inputs_lst.append(inputs)

   inputs_tensor = torch.stack(inputs_lst).to(device)
   return inputs_tensor

def custom_collate_draft_2(batch, pad_token_id=50256, device="cpu"):
   batch_max_length = max(len(item) + 1 for item in batch)
   inputs_lst, targets_lst = [], []

   for item in batch:
      new_item = item.copy()
      new_item += [pad_token_id]
      padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

      inputs = torch.tensor(padded[:-1])
      targets = torch.tensor(padded[1:])
      inputs_lst.append(inputs)
      targets_lst.append(targets)

   inputs_tensor = torch.stack(inputs_lst).to(device)
   targets_tensor = torch.stack(targets_lst).to(device)
   return inputs_tensor, targets_tensor

def custom_collate_fn(batch, 
                      pad_token_id=50256, 
                      ignore_index=-100, 
                      allowed_max_length=None, 
                      device="cpu"):
   batch_max_length = max(len(item) + 1 for item in batch)
   inputs_lst, targets_lst = [], []
   
   for item in batch:
      new_item = item.copy()
      new_item += [pad_token_id]
      padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

      inputs = torch.tensor(padded[:-1])
      targets = torch.tensor(padded[1:])

      mask = targets == pad_token_id
      indices = torch.nonzero(mask).squeeze()
      if (indices.numel() > 1):
         targets[indices[1:]] = ignore_index

      if allowed_max_length is not None:
         inputs = inputs[:allowed_max_length]
         targets = targets[:allowed_max_length]

      inputs_lst.append(inputs)
      targets_lst.append(targets)
 
   inputs_tensor = torch.stack(inputs_lst).to(device)
   targets_tensor = torch.stack(targets_lst).to(device)
   return inputs_tensor, targets_tensor

if __name__ == "__main__":
   file_path = "instruction-data.json"
   url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
          "/main/ch07/01_main-chapter-code/instruction-data.json")
   data = download_and_load_file(file_path, url)
   print(f"Number of entries:", len(data))

   question_id = 999
   model_input = format_input(data[question_id])
   desired_response = f"\n\n### Response\n{data[question_id]['output']}"
   print(model_input + desired_response)

   train_portion = int(len(data) * 0.85)
   test_portion = int(len(data) * 0.1)
   val_portion = len(data) - train_portion - test_portion

   train_data = data[:train_portion]
   test_data = data[train_portion: train_portion + test_portion]
   val_data = data[-val_portion:]

   print(len(train_data))
   print(len(test_data))
   print(len(val_data))

   #inputs_1 = [0, 1, 2, 3, 4]
   #inputs_2 = [5, 6]
   #inputs_3 = [7, 8, 9]
   #batch = (inputs_1, inputs_2, inputs_3)
   #print(custom_collate_draft_1(batch))

   #inputs, targets = custom_collate_draft_2(batch)
   #print(inputs)
   #print(targets)

   #inputs, targets = custom_collate_fn(batch)
   #print(inputs)
   #print(targets)

   device = 'cpu'
   tokenizer = tiktoken.get_encoding("gpt2")
   customized_collate_fn = partial(
                              custom_collate_fn, 
                              device=device, 
                              allowed_max_length=1024)
   num_workers = 0
   batch_size = 8
   
   torch.manual_seed(123)
   
   train_dataset = InstructionDataset(train_data, tokenizer)
   train_loader = DataLoader(
                     train_dataset, 
                     batch_size=batch_size, 
                     collate_fn=customized_collate_fn,
                     shuffle=True,
                     drop_last=True,
                     num_workers=num_workers)

   val_dataset = InstructionDataset(val_data, tokenizer)
   val_loader = DataLoader(
                     val_dataset, 
                     batch_size=batch_size, 
                     collate_fn=customized_collate_fn,
                     shuffle=True,
                     drop_last=True,
                     num_workers=num_workers)

   test_dataset = InstructionDataset(test_data, tokenizer)
   test_loader = DataLoader(
                     test_dataset, 
                     batch_size=batch_size, 
                     collate_fn=customized_collate_fn,
                     shuffle=True,
                     drop_last=True,
                     num_workers=num_workers)

   #print("Train loader:")
   #for inputs, targets in train_loader:
   #   print(inputs.shape, targets.shape)

   
   CONFIG = {
      "vocab_size": 50257,
      "context_length": 1024,
      "drop_rate": 0.0,
      "qkv_bias": True,
      "emb_dim": 1280,
      "n_layers": 36,
      "n_heads": 20
   }
   
   model_size = "774M"
   
   settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")
   
   model = GPTModel(CONFIG)
   load_weights_into_gpt(model, params)
   #model.eval()
   #
   #torch.manual_seed(123)
   #input_text = format_input(val_data[0])
   #print("-----------")
   #print(input_text)

   #token_ids = generate(model=model,
   #                     idx=text_to_token_ids(input_text, tokenizer),
   #                     max_new_tokens=35,
   #                     context_size=CONFIG["context_length"],
   #                     eos_id=50256)
   #generated_text = token_ids_to_text(token_ids, tokenizer)
   #response_text = generated_text
   #print("-----------")
   #print(response_text)
   #print("-----------")

   device = "cuda"
   model.to(device)

   with torch.no_grad():
       train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
       val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)

   print("Training losss:", train_loss)
   print("Validation losss:", val_loss)

   start_time = time.time()
   optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
   num_epochs = 5
   train_losses, val_losses, tokens_seen = train_model_simple(
           model, train_loader, val_loader, optimizer, device,
           num_epochs=num_epochs, eval_freq=5, eval_iter=5,
           start_context=format_input(val_data[0]), tokenizer=tokenizer)
   end_time = time.time()
   execution_time_minutes = (end_time - start_time) / 60
   print(f"Training completed in {execution_time_minutes: .2f} minute")

   for entry in test_data[:3]:
      input_text = format_input(entry)
      token_ids = generate(model=model,
                           idx=text_to_token_ids(input_text, tokenizer).to(device),
                           max_new_tokens=256,
                           context_size=CONFIG["context_length"],
                           eos_id=50256)
      generated_text = token_ids_to_text(token_ids, tokenizer)

      response_text = (generated_text[len(input_text):])
      print(input_text)
      print(f"\nCorrect response\n>>{entry['output']}")
      print(f"\nModel response\n>>{response_text}")
      print("------------")

   
   for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
      input_text = format_input(entry)

      token_ids = generate(
              model=model,
              idx=text_to_token_ids(input_text, tokenizer).to(device),
              max_new_tokens=256,
              context_size=CONFIG["context_length"],
              eos_id=50256)
      generated_text = token_ids_to_text(token_ids, tokenizer)

      response_text = (generated_text[len(input_text):]).replace("### Response.", "").strip()
      test_data[i]["model_response"] = response_text

   with open("instruction-data-with-response-774m-5-epoch.json", "w") as file:
      json.dump(test_data, file, indent=4)

   torch.save(model.state_dict(), "gpt-355m-sft-5-epoch.pth")
   print("Model saved")
