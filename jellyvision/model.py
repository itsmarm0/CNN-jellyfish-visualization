"""Four inspectable convolution blocks, retaining the original project concept."""
import torch
from torch import nn


class JellyfishCNN(nn.Module):
    def __init__(self,num_classes=6):
        super().__init__()
        channels=(3,24,48,96,128)
        self.blocks=nn.ModuleList([
            nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),
                          nn.ReLU(inplace=False),nn.MaxPool2d(2),nn.Dropout2d(.10))
            for a,b in zip(channels,channels[1:])])
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),
                                      nn.Linear(128*9,128),nn.ReLU(),nn.Dropout(.35),
                                      nn.Linear(128,num_classes))
    def forward(self,x):
        for block in self.blocks: x=block(x)
        return self.classifier(x)

    @property
    def feature_layers(self):
        return {f"conv{i+1}":block[2] for i,block in enumerate(self.blocks)}
