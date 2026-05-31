# load food 101 datset from torchvision

import torch
from torchvision import datasets, transforms
def load_data(batch_size=32):
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224 , scale = (0.8 , 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness = 0.2 , contrast = 0.2 , hue = 0.1 , saturation = 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485 , 0.456 , 0.406] , std=[0.229 , 0.224 , 0.225])
    ])
    data = datasets.Food101(root='data', split='train', download=True, transform=transform)
    train_size = int(0.8 * len(data))
    val_size = len(data) - train_size
    train_data, val_data = torch.utils.data.random_split(data, [train_size, val_size])
    test_data = datasets.Food101(root='data', split='test', download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True , num_workers = 8 , pin_memory = True , persistent_workers = True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False , num_workers = 8 , pin_memory = True , persistent_workers = True)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers = 8 , pin_memory = True , persistent_workers = True)
    return train_loader, val_loader, test_loader
