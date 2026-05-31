import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):

    def __init__(self , in_channels , out_channels , kernel_size , stride , padding = 0):
        super(ConvBlock , self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels , out_channels , kernel_size , stride , padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    
    def forward(self , x):

        return self.block(x)
    
class InceptionModule(nn.Module):

    def __init__(self , in_channels , out_1x1 , red_3x3 , out_3x3 , red_5x5 , out_5x5 , out_1x1pool):
        super(InceptionModule , self).__init__()

        self.branch1 = ConvBlock(in_channels , out_1x1 , 1 , 1 , 0)

        self.branch2 = nn.Sequential(
            ConvBlock(in_channels , red_3x3 , 1 , 1 , 0),
            ConvBlock(red_3x3 , out_3x3 , 3 , 1 , 1)
        )

        self.branch3 = nn.Sequential(
            ConvBlock(in_channels , red_5x5 , 1, 1 , 0),
            ConvBlock(red_5x5 , out_5x5 , 5 , 1 , 2)
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3 , 1 , 1),
            ConvBlock(in_channels , out_1x1pool , 1 , 1 , 0)
        )
    
    def forward(self , x):

        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        return torch.cat([x1 ,x2 , x3 , x4] , 1)

class AuxilaryLoss(nn.Module):

    def __init__(self , in_channels , num_classes):
        super(AuxilaryLoss , self).__init__()

        self.block = nn.Sequential(
            nn.AvgPool2d(5 , 3),
            ConvBlock(in_channels , 128 , 1 , 1 , 0),
            nn.Flatten(),
            nn.Linear(4 * 4 * 128 , 1024),
            nn.ReLU(),
            nn.Dropout(p = 0.7),
            nn.Linear(1024 , num_classes)
        )
    
    def forward(self, x):

        return self.block(x)


class GoogLeNet(nn.Module):

    def __init__(self , num_classes):

        super(GoogLeNet , self).__init__()

        self.stem = nn.Sequential(
            ConvBlock(3 , 64 , 7 , 2  , 3),
            nn.MaxPool2d(3 , 2 , 1),
            ConvBlock(64 , 64 , 1 , 1 , 0),
            ConvBlock(64 , 192 , 3 , 1 , 1),
            nn.MaxPool2d(3 , 2 , 1)
        )

        self.inception1 = InceptionModule(192 , 64 , 96 , 128 , 16, 32 , 32)
        self.inception2 = InceptionModule(256 , 128 , 128 , 192 , 32 , 96 , 64)
        self.maxpool3 = nn.MaxPool2d(3 , 2 ,1)

        self.inception3 = InceptionModule(480 , 192,  96 , 208 , 16 , 48 , 64)
        self.aux1 = AuxilaryLoss(512 , num_classes)

        self.inception4 = InceptionModule(512 , 160 , 112, 224 , 24 , 64 ,64)
        self.inception5 = InceptionModule(512 , 128 , 128 , 256 , 24 , 64 ,64)
        self.inception6 = InceptionModule(512 , 112 ,144 , 288 , 32 , 64 ,64)
        self.aux2 = AuxilaryLoss(528 , num_classes)

        self.inception7 = InceptionModule(528 , 256 , 160 , 320 , 32 , 128 , 128)
        self.maxpool4 = nn.MaxPool2d(3 , 2 , 1)

        self.inception8 = InceptionModule(832 , 256 , 160 , 320 , 32 , 128 , 128)
        self.inception9 = InceptionModule(832 , 384 , 192 , 384 , 48 , 128 , 128)
        
        self.classifier = nn.Sequential(
            nn.AvgPool2d(7 , 1 , 0),
            nn.Flatten(),
            nn.Dropout(p = 0.4),
            nn.Linear(1024 , num_classes)
        )

    def forward(self ,x):

        x = self.stem(x)

        x = self.inception1(x)
        x = self.inception2(x)
        x = self.maxpool3(x)

        x = self.inception3(x)
        if self.training:
            aux1_out = self.aux1(x)

        x = self.inception4(x)
        x = self.inception5(x)
        x = self.inception6(x)

        if self.training:
            aux2_out = self.aux2(x)
        
        x = self.inception7(x)
        x = self.maxpool4(x)

        x = self.inception8(x)
        x = self.inception9(x)

        x = self.classifier(x)

        if self.training:
            return x , aux1_out , aux2_out

        else:
            return x
