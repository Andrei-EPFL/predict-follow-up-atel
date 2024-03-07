#!/usr/bin/env python
import torch

class UNet(torch.nn.Module):
    """
    Module to implement simple LeNet type convnet.

    Attributes:

    in_channels: int
        Number of channels in the input.
    out_channels_1: int
        Number of output channels of first convolutional layer.
    out_channels_2: int
        Number of output channels of second convolutional layer.
    kernel_size_1: int
        Kernel size of first convolutional layer.
    kernel_size_2: int
        Kernel size of second convolutional layer.
    n_hidden: int
        Number of hidden layers in the Linear layer.
    n_classes: int
        Number of output units (classes).
    conv: Module
        Convolutional part of the model.
    dense: Module
        Fully connected part of the model.

    Methods:

    forward:
        Compute the output of the model.

    """


    def __init__(self):
        super().__init__()

        self.conv = torch.nn.Sequential(torch.nn.Conv1d(6, 32, 3, stride=1, padding="same"),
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
                                        
                                        torch.nn.Conv1d(32, 6, 1, stride=1, padding="same"),
                                       )

                                        
    def forward(self, x):
        """
        Compute the output of the model

        Parameters

        x: Tensor shape (batch_size, n_channels, 14, 14)
            Input to the model
        
        Returns

        out: Tensor shape (batch_size, n_classes)
            Predictions of the model

        """

        out = self.conv(x)
        return out
