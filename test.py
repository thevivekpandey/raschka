from importlib.metadata import version
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = (
   "Hello, do you like tea? <|endoftext|> In the sunlit terrache of someunknownPlace."    
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.decode(integers)
print(strings)

for i in integers:
   print(tokenizer.decode([i]))
