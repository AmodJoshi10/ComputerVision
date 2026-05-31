import torch
from torch.amp.autocast_mode import autocast
from tqdm import tqdm

def train(model, train_loader, criterion, optimizer, device : str , scaler):

    print(f"Training on device : {device}")
  
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    best_loss = float("inf")
    best_acc = float("-inf")

    for inputs , labels in tqdm(train_loader , desc="Training" , leave=False):
        
        inputs , labels = inputs.to(device) , labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type=device , dtype = torch.float16):
            outputs = model(inputs)
            
            if isinstance(outputs , tuple):
                loss1 = criterion(outputs[0] , labels)
                loss2 = criterion(outputs[1] , labels)
                loss3 = criterion(outputs[2] , labels)
                loss = loss1 + 0.3*loss2 + 0.3*loss3
                outputs = outputs[0]
            else:
                loss = criterion(outputs , labels)
                
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)   
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = train_correct / train_total

    return epoch_loss, epoch_acc

def val(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(val_loader , desc="Validation" , leave=False):
            
            inputs, labels = inputs.to(device), labels.to(device)
            with autocast(device_type = device , dtype = torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    epoch_loss = val_loss / len(val_loader.dataset)
    epoch_acc = val_correct / val_total

    return epoch_loss, epoch_acc

def test(model, test_loader, criterion, device):
    model.eval() 
    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader , desc="Testing" , leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            with autocast(device_type=device , dtype = torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            test_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    epoch_loss = test_loss / len(test_loader.dataset)
    epoch_acc = test_correct / test_total

    return epoch_loss, epoch_acc 
    