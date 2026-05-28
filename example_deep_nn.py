import torch
import torch.nn as nn
from dummy_gpt import GELU

class ExampleDeepNeuralNetwork(nn.Module):
   def __init__(self, layer_sizes, use_shorcut):
      super().__init__()
      self.use_shorcut = use_shorcut
      self.layers = nn.ModuleList([
         nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
         nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
         nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
         nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
         nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())])

   #BUGGY
   def forward1(self, x):
      y = x
      x = self.layers[0](x)
      for i in range(1, len(self.layers)):
         if x.shape == y.shape:
            y = x
            print('in if')
            x = self.layers[i](x + y)
         else:
            print('in else')
            x = self.layers[i](x)
      return x

   def forward(self, x):
      for layer in self.layers:
         layer_output = layer(x)
         if x.shape == layer_output.shape:
            print('in if')
            x = x + layer_output
         else:
            print('in else')
            x = layer_output
      return x

layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([1., 0., -1.])
torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(layer_sizes, use_shorcut=True)

def print_gradients(model, x):
   output = model(x)
   target = torch.tensor([0.])

   loss = nn.MSELoss()
   loss = loss(output, target)

   loss.backward()

   for name, param in model.named_parameters():
      if 'weight' in name:
         print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

print_gradients(model_without_shortcut, sample_input)
