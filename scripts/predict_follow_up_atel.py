import torch
import os
import argparse
from torchsummary import summary
from models import UNet
import numpy as np
from create_data_sets import create_dataset

if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'
    
print(device)

model = UNet()
print(model)

model.load_state_dict(torch.load("./UNET_MODEL_14_03_2024_30_EPOCHS_BS_2_LR_0.1_1"))

pytorch_total_params = sum(p.numel() for p in model.parameters())
pytorch_total_params_rg = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Training model of class: {model.__class__.__name__}")
print(f"The model has: {pytorch_total_params} params and {pytorch_total_params_rg} params that require grad.")
    
learning_rate=0.1
criterion = torch.nn.MSELoss()
criterion1 = torch.nn.L1Loss()
criterion2 = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', verbose=True)

_input, _target = create_dataset()
# print(input_.size(), target_.size())

train_input  =  _input[0:230, :, :]
train_target = _target[0:230, :, :]

validation_input  =  _input[230:, :, :]
validation_target = _target[230:, :, :]
print(train_input.min(), train_input.max())

model.eval()
out = model(validation_input)
out[out< 3e-2] = 0
validation_target[validation_target<3e-2]
np.savetxt("./output.dat", out.detach().numpy()[0].T, fmt='%.3f')
np.savetxt("./target.dat", validation_target.detach().numpy()[0].T, fmt='%.3f')
print(np.unique(out.detach().numpy()[0] - validation_target.detach().numpy()[0], return_counts=True))
exit()

n_epochs = 30
batch_size = 2

# print(validation_target.shape)
# tmp = torch.zeros_like(validation_target)
# tmp_loss = criterion(tmp, validation_target)

# # print(tmp_loss)
all_train_losses = []
all_validation_losses = []

output = torch.ones(validation_target.shape) /2.
# print(output.sum(), train_target.sum())
loss = criterion2(validation_target, validation_target)
        
for i in range(1, 6):
    loss = +criterion2(output[:, i, : ], validation_target[:, i, : ])

print(loss.item())

for epoch in range(n_epochs):
    train_losses = []
    for batch in range(0, 230, batch_size):
        # print(epoch, batch)
        model.train()
        output = model(train_input.narrow(0, batch, batch_size))
        
        loss = criterion(output, train_target.narrow(0, batch, batch_size))
        # loss0 = 0.00005 * criterion(output.sum(), train_target.narrow(0, batch, batch_size).sum())
        # loss1 = 10000 * criterion1(output, train_target.narrow(0, batch, batch_size))
        # loss = criterion2(output[:, 0, : ], train_target.narrow(0, batch, batch_size)[:, 0, : ])
        
        # for i in range(1, 6):
            # loss = +criterion2(output[:, i, : ], train_target.narrow(0, batch, batch_size)[:, i, : ])
        # loss = loss0 + loss1
        # print(loss0, loss1, train_target.narrow(0, batch, batch_size).sum(), output.sum(), output.min(), output.max())
        
        train_losses.append(loss.item())
        model.zero_grad()
        loss.backward()
        optimizer.step()
        
    with torch.no_grad():
        model.eval()
        out = model(validation_input)
        val_loss = criterion(out, validation_target)
        train_loss = sum(train_losses) / len(train_losses)
           
        print(epoch, batch, train_loss, val_loss, out.min(), out.max())
        all_train_losses.append(train_loss)
        all_validation_losses.append(val_loss)
        
        # print(validation_target[0, :,:], out[0, :,:])

torch.save(model.state_dict(), "./UNET_MODEL_14_03_2024_30_EPOCHS_BS_2_LR_0.1_1")
        
# with torch.no_grad():
#     model.eval()
#     out = model(validation_input[0:, :,:])
#     np.save("./target.dat", validation_target[0:, :,:])
#     np.save("./output.dat", out)
#     print(out, validation_target[0:, :,:])

# print(all_train_losses, all_validation_losses)
