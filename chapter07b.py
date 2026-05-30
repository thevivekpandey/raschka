import psutil
import urllib.request
import json
import os
from chapter07a import download_and_load_file, format_input
from tqdm import tqdm

def check_if_running(process_name):
    running = False
    for proc in psutil.process_iter(["name"]):
        if process_name in proc.info["name"]:
            running = True
            break
    return running

def query_model(prompt, model="llama3", url="http://localhost:11434/api/chat"):
   data = {
      "model": model,
      "messages": [{"role": "user", "content": prompt}],
      "options": {
         "seed": 123,
         "temperature": 0,
         "num_ctx": 2048
      }
   }

   payload = json.dumps(data).encode("utf-8")
   request = urllib.request.Request(url, data=payload, method="POST")

   request.add_header("Content-Type", "application/json")
   response_data = ""
   with urllib.request.urlopen(request) as response:
      while True:
          line = response.readline().decode("utf-8")
          if not line:
              break
          response_json = json.loads(line)
          response_data += response_json["message"]["content"]
   return response_data

def generate_model_scores(json_data, json_key, model="llama3"):
   scores = []
   for entry in tqdm(json_data, desc="Scoring entries"):
      model_response = entry["model_response"].replace("### Response:", "").strip()
      prompt = (
              f"Given the input `{format_input(entry)}` "
              f"and correct output `{entry['output']}`, "
              f"score the model response `{model_response}`"
              f" on a scale from 0 to 100 where 100 is the best score."
              f" Respond with integer number only"
      )
      score = query_model(prompt, model)
      try:
          scores.append(int(score))
      except ValueError:
          print(f"Could not convert scores: {score}")
          continue
   return scores

ollama_running = check_if_running("ollama")

if not ollama_running:
    raise RuntimeError("Ollama not running")

print("Ollama running:", check_if_running("ollama"))
        
with open("instruction-data-with-response-774m-2-epoch.json", "r") as file:
   test_data = json.load(file)

for entry in test_data[:3]:
    model_response = entry["model_response"].replace("### Response:", "").strip()
    prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{model_response}`"
            f" on a scale from 0 to 100 where 100 is the best score."
            f" Respond with integer number only"
    )
    print("See prompt: ", prompt)
    print("\Dataset response")
    print(">>", entry["output"])
    print("\nModel reponse")
    print(">>", model_response)
    print("\nScore")
    print(">>", query_model(prompt))
    print("\n----------------")

scores = generate_model_scores(test_data, "model_response")
print(f"Number of scores: {len(scores)} of {len(test_data)}")
print(f"Average score: {sum(scores) / len(scores): .2f}\n")
