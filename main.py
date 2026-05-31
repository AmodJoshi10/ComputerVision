import torch
from utils.helper import set_seed , save_checkpoint , load_checkpoint , load_yaml
from eval import train , test , val
from load_data import load_data
import torch.optim as optim
import torch.nn as nn
import wandb
from tqdm import tqdm
from torch.amp.grad_scaler import GradScaler
import argparse
from models import MODEL_MAP

def main():

    parser = argparse.ArgumentParser(description = "Training CV models from scratch")

    parser.add_argument(
        '-c' , '--config',
        type = str,
        required = True,
        help = "Path to Yaml configuration file"
    )

    args = parser.parse_args()

    config = load_yaml(args.config)

    print("---- Loaded Configuration ----")
    print(f"Model Name : {config["model"]["name"]} | Pretrained : {config["model"]["pretrained"]}")
    print(f"Training Config : {config["training"]}")

    set_seed(config["training"]["seed"])

    train_loader , val_loader , test_loader = load_data(batch_size = config["training"]["batch_size"])

    model = MODEL_MAP[config["model"]["name"]](num_classes = config["dataset"]["num_classes"])
    model = model.to(config["training"]["device"])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters() , lr = config["training"]["learning_rate"] , weight_decay = 0.2)
    epochs = config["training"]["epochs"]
    scaler = GradScaler(device = config["training"]["device"])
    epoch = 1

    if config["training"]["crash"] == True:
        checkpoint = load_checkpoint("alexnet.pth")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch = checkpoint["epoch"]

        print("Started Training from last saved model parameters")

    wandb.init(project = "cifar-10" , name = "alexnet")
    best_loss = float("inf")
    best_acc = float("-inf")
    best_model = False
    last_loss = float("inf")
    last_acc = float("-inf")

    for epoch in range(epoch , epochs) :
        train_loss , train_acc = train(model , train_loader , criterion , optimizer , config["training"]["device"] , scaler)
        print(f"Epoch : {epoch} | Training Loss : {train_loss:.4f} | Training Accuracy : {train_acc:.4f}")

        if train_loss < best_loss and train_acc > best_acc:
            best_loss = train_loss 
            best_acc = train_acc
            best_model = True
        
        if train_loss < last_loss and train_acc > last_acc:

            checkpoint = {
                "model" : model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "epoch" : epoch,
                "loss" : train_loss,
                "acc" : train_acc 
            }
            checkpoint_file = "alexnet.pth"
            save_checkpoint(checkpoint , checkpoint_file)

            last_loss = train_loss
            last_acc = train_acc

            print("Checkpoint saved")

        if best_model:
            best_model = False
            checkpoint = {
            "best_model" : model.state_dict(),
            "loss" : best_loss,
            "acc" : best_acc 
        }
            checkpoint_file = "best_alexnet.pth"
            save_checkpoint(checkpoint , checkpoint_file)

            print("Best Model Saved")

        if epoch % 5 == 0:
            val_loss , val_acc = val(model , val_loader , criterion , config["training"]["device"])
            print(f"Epoch : {epoch + 1} | Validation Loss : {val_loss:.4f} | Validation Accuracy : {val_acc:.4f}")
            wandb.log(
                data = {
                    "train_loss" : train_loss,
                    "train_acc" : train_acc,
                    "val_loss" : val_loss,
                    "val_acc" : val_acc,
                    "epoch" : epoch
                } ,
                step = epoch
            )
        else:
            wandb.log(
            data = {
                "train_loss" : train_loss,
                "train_acc" : train_acc,
                "epoch" : epoch
            } ,
            step = epoch
            )

    test_loss , test_acc = test(model , test_loader , criterion , config["training"]["device"])
    print(f"Test Loss : {test_loss} | Test Accuracy : {test_acc}")
        

if __name__ == '__main__':
    main()