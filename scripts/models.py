import torch

class UNet(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.unet = torch.nn.Sequential(torch.nn.Conv1d(1, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(32, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.MaxPool1d(kernel_size=2, stride=2),
                                        
                                        torch.nn.Conv1d(32, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(64, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        torch.nn.MaxPool1d(kernel_size=2, stride=2),
                                        
                                        torch.nn.Conv1d(64, 256, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(256),
                                        torch.nn.ReLU(),
                                       
                                        torch.nn.Conv1d(256, 256, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(256),
                                        torch.nn.ReLU(),
                                                                                
                                        torch.nn.Upsample(scale_factor=2, mode='nearest'),
                                        torch.nn.Conv1d(256, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Conv1d(64, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Upsample(scale_factor=2, mode='nearest'),
                                        torch.nn.Conv1d(64, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(32, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Conv1d(32, 1, 1, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(1),
                                        
                                        # torch.nn.ReLU(),
                                        torch.nn.Sigmoid(),
                                       )
        # for layer in self.conv.children():
        #     if isinstance(layer, torch.nn.Conv1d):
        #         torch.nn.init.normal_(layer.weight, mean=0, std=0.001)
        #         torch.nn.init.normal_(layer.bias, mean=0, std=0.001)
                                        
    def forward(self, x):
        out = self.unet(x)
        return out

    
class UNet_2(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.unet = torch.nn.Sequential(torch.nn.Conv1d(1, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(32, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.MaxPool1d(kernel_size=2, stride=2),
                                        
                                        torch.nn.Conv1d(32, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(64, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        torch.nn.MaxPool1d(kernel_size=2, stride=2),
                                        
                                        torch.nn.Conv1d(64, 256, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(256),
                                        torch.nn.ReLU(),
                                       
                                        torch.nn.Conv1d(256, 512, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(512),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Conv1d(512, 256, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(256),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Upsample(scale_factor=2, mode='nearest'),
                                        torch.nn.Conv1d(256, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Conv1d(64, 64, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(64),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Upsample(scale_factor=2, mode='nearest'),
                                        torch.nn.Conv1d(64, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        torch.nn.Conv1d(32, 32, 3, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(32),
                                        torch.nn.ReLU(),
                                        
                                        torch.nn.Conv1d(32, 1, 1, stride=1, padding="same"),
                                        torch.nn.BatchNorm1d(1),
                                        
                                        # torch.nn.ReLU(),
                                        torch.nn.Sigmoid(),
                                       )
        # for layer in self.conv.children():
        #     if isinstance(layer, torch.nn.Conv1d):
        #         torch.nn.init.normal_(layer.weight, mean=0, std=0.001)
        #         torch.nn.init.normal_(layer.bias, mean=0, std=0.001)
                                        
    def forward(self, x):
        out = self.unet(x)
        return out
    


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.mlp = torch.nn.Sequential(torch.nn.Linear(6, 1024),
                                        torch.nn.ReLU(),
                                        torch.nn.Linear(1024, 1),
                                        # torch.nn.Sigmoid(),                                        
                                       )
        # for layer in self.conv.children():
        #     if isinstance(layer, torch.nn.Conv1d):
        #         torch.nn.init.normal_(layer.weight, mean=0, std=0.001)
        #         torch.nn.init.normal_(layer.bias, mean=0, std=0.001)
                                        
    def forward(self, x):
        out = self.mlp(x)
        out = out.view(-1)
        return out
