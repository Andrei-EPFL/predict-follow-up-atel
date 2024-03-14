import torch
import os
import argparse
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
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', verbose=True)
metric = BinaryF1Score(threshold=0.5)
# metric = BinaryAccuracy(threshold=0.5)

train_input, train_target, validation_input, validation_target = provide_labeled_concepts()
# print(input_.size(), target_.size())


n_epochs = 300
batch_size = 2

# print(validation_target.shape)
# tmp = torch.zeros_like(validation_target)
# tmp_loss = criterion(tmp, validation_target)

# # print(tmp_loss)
all_train_losses = []
all_validation_losses = []

for epoch in range(n_epochs):
    train_losses = []
    for batch in range(0, 16, batch_size):

        model.train()
        output = model(train_input.narrow(0, batch, batch_size))
        
        loss = criterion(output, train_target.narrow(0, batch, batch_size))
        
        # metric.update(torch.sigmoid(output), train_target.narrow(0, batch, batch_size))

        train_losses.append(loss.item())
        
        model.zero_grad()
        loss.backward()
        optimizer.step()
        
    with torch.no_grad():
        model.eval()
        out = model(train_input)
        # metric.update(torch.sigmoid(out), train_target)
        train_loss = criterion(out, train_target)
        
        if epoch == 199:
            print(torch.sigmoid(out),train_target)

        out = model(validation_input)
        metric.update(torch.sigmoid(out), validation_target)
        
        val_loss = criterion(out, validation_target)
        print(epoch, metric.compute(), train_loss, val_loss)
        metric.reset()
        
        if epoch == 199:
            print(torch.sigmoid(out), validation_target)
            
    #         train_loss = sum(train_losses) / len(train_losses)
           
#         print(epoch, batch, train_loss, val_loss, out.min(), out.max())
#         all_train_losses.append(train_loss)
#         all_validation_losses.append(val_loss)



# with torch.no_grad():
    # model.eval()
    # out = model(validation_input[0:, :,:])
    # np.save("./target.dat", validation_target[0:, :,:])
    # np.save("./output.dat", out)
    # print(out, validation_target[0:, :,:])

print(all_train_losses, all_validation_losses)
