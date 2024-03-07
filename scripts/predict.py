import torch
import os
import argparse

# from convnet import ConvNet, Baseline


if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'
    
print(device)

