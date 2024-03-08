import torch
import os
import argparse
from torchsummary import summary
from convnet import UNet
import numpy as np
from create_data_sets import create_dataset

if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'
    
print(device)

model = UNet()
print(model)

pytorch_total_params = sum(p.numel() for p in model.parameters())
pytorch_total_params_rg = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Training model of class: {model.__class__.__name__}")
print(f"The model has: {pytorch_total_params} params and {pytorch_total_params_rg} params that require grad.")
    
learning_rate=1e-3
criterion = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', verbose=True, )

_input, _target = create_dataset()
# print(input_.size(), target_.size())

train_input  =  _input[0:250, :, :]
train_target = _target[0:250, :, :]

validation_input  =  _input[250:, :, :]
validation_target = _target[250:, :, :]


n_epochs = 10
batch_size = 10

all_train_losses = []
all_validation_losses = []

for epoch in range(n_epochs):
    train_losses = []
    for batch in range(0, 250, batch_size):
        print(epoch, batch)
        model.train()
        output = model(train_input.narrow(0, batch, batch_size))

        loss = criterion(output, train_target.narrow(0, batch, batch_size))

        train_losses.append(loss.item())
        model.zero_grad()
        loss.backward()
        optimizer.step()
        
    with torch.no_grad():
        model.eval()
        out = model(validation_input)
        val_loss = criterion(out, validation_target)
        train_loss = sum(train_losses) / len(train_losses)

        all_train_losses.append(train_loss)
        all_validation_losses.append(val_loss)


print(all_train_losses, all_validation_losses)
