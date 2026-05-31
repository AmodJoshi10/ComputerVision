import torch
import torch.nn as nn
import torch.nn.functional as F

class VGG16(nn.Module):

    def __init__(self , num_classes = 101):
        super(VGG16 , self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3 ,64 , 3 ,1 ,1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),
            nn.Conv2d(64 , 64 , 3 , 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2 , 2),

            nn.Conv2d(64 ,128 , 3 ,1 ,1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace = True),
            nn.Conv2d(128 , 128 , 3 , 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2 , 2),
            

            nn.Conv2d(128 ,256 , 3 ,1 ,1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace = True),
            nn.Conv2d(256 , 256 , 3 , 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace = True),
            nn.Conv2d(256 , 256 , 3 , 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2 , 2),

            nn.Conv2d(256 ,512 , 3 ,1 ,1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.Conv2d(512 , 512 , 3 , 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.Conv2d(512 , 512 , 3 , 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2 , 2),

            nn.Conv2d(512 ,512 , 3 ,1 ,1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.Conv2d(512 , 512 , 3 , 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.Conv2d(512 , 512 , 3 , 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2 , 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 512 , 1024),
            nn.Dropout(p = 0.5),
            nn.ReLU(inplace = True),
            nn.Linear(1024 , 1024),
            nn.Dropout(p = 0.5),
            nn.ReLU(inplace = True),
            nn.Linear(1024 , num_classes)
        )
    
    def forward(self , x):
        x = self.features(x)
        x = self.classifier(x)

        return x