import torch
import os
import argparse
import torch.nn.functional as F
from torchsummary import summary
from torcheval.metrics import BinaryF1Score, BinaryAccuracy

from models import MLP
import numpy as np

from create_data_sets import provide_labeled_concepts

if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'
    
print(device)

model = MLP()
print(model)

pytorch_total_params = sum(p.numel() for p in model.parameters())
pytorch_total_params_rg = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Training model of class: {model.__class__.__name__}")
print(f"The model has: {pytorch_total_params} params and {pytorch_total_params_rg} params that require grad.")


learning_rate=1e-2
criterion = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
metric = BinaryF1Score(threshold=0.5)
# metric = BinaryAccuracy(threshold=0.5)

train_input, train_target, validation_input, validation_target, l_t_1, l_t_0 = provide_labeled_concepts()

n_epochs = 100
batch_size = 2

all_train_losses = []
all_validation_losses = []

for epoch in range(n_epochs):
    train_losses = []
    for batch in range(0, l_t_1 + l_t_0, batch_size):

        model.train()
        weight = ((l_t_0 / l_t_1) ** train_target.narrow(0, batch, batch_size))
        output = model(train_input.narrow(0, batch, batch_size))
        
        loss = F.binary_cross_entropy_with_logits(output, train_target.narrow(0, batch, batch_size), weight=weight)
        
        # loss = criterion(output, train_target.narrow(0, batch, batch_size), weight=weight)
        
#         # metric.update(torch.sigmoid(output), train_target.narrow(0, batch, batch_size))

#         train_losses.append(loss.item())
        
        model.zero_grad()
        loss.backward()
        optimizer.step()
        
    with torch.no_grad():
        print(f"Epoch: {epoch}")
        model.eval()
        out = model(train_input)
      
        metric.update(torch.sigmoid(out), train_target)
        print(metric.compute())
        metric.reset()
        
        weight = ((l_t_0 / l_t_1) ** train_target)
        train_loss = F.binary_cross_entropy_with_logits(out, train_target, weight=weight)

        val_out = model(validation_input)
        metric.update(torch.sigmoid(val_out), validation_target)
        print(metric.compute())
        metric.reset()
        
        weight = ((l_t_0 / l_t_1) ** validation_target)
        val_loss = F.binary_cross_entropy_with_logits(val_out, validation_target, weight=weight)
        print(train_loss, val_loss)
        
            
#         train_loss = sum(train_losses) / len(train_losses)
           
#         all_train_losses.append(train_loss)
#         all_validation_losses.append(val_loss)



# with torch.no_grad():
    # model.eval()
    # out = model(validation_input[0:, :,:])
    # np.save("./target.dat", validation_target[0:, :,:])
    # np.save("./output.dat", out)
    # print(out, validation_target[0:, :,:])

print(all_train_losses, all_validation_losses)
