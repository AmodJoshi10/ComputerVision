import random
import numpy as np
import torch
import os
import yaml

def set_seed(seed = 42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    print(f"Global seed set to {seed}")

def save_checkpoint(checkpoint , checkpoint_file):
  os.makedirs("checkpoints" , exist_ok = True)
  checkpoint_path = os.path.join("checkpoints" , checkpoint_file)
  torch.save(checkpoint , checkpoint_path)

def load_checkpoint(checkpoint_file):
  if os.path.isdir("checkpoints") is None:
    print("Error checkpoints folder does not exist")
  else:
    checkpoint_path = os.path.join("checkpoints" , checkpoint_file)
    checkpoint = torch.load(checkpoint_path , weights_only=False)
    return checkpoint
  
def load_yaml(path):
    path = os.path.join("configs" , path)
    print(path)
    with open(path , "r") as file:
        config = yaml.safe_load(file)
    return config
  