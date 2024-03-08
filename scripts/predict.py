import torch
import os
import argparse
from torchsummary import summary
from convnet import UNet
import numpy as np

if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'
    
print(device)

model = UNet()
print(model)
summary(model, tensor_.size())

pytorch_total_params = sum(p.numel() for p in model.parameters())
pytorch_total_params_rg = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Training model of class: {model.__class__.__name__}")
print(f"The model has: {pytorch_total_params} params and {pytorch_total_params_rg} params that require grad.")
    
    
learning_rate=1e-3
criterion = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', verbose=True, )


first  = torch.from_numpy(np.load("../data/data_vectors/ATEL_11986.dat.npy")[:-1,:])
second = torch.from_numpy(np.load("../data/data_vectors/ATEL_12341.dat.npy")[:-1,:])

output = model(first.T.view(-1, 6, 4984).float())

loss_out = criterion(output, second.T.view(-1, 6, 4984).float())

loss_out.item()
model.zero_grad()
loss_out.backward()
optimizer.step()