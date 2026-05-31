from .alexnent import AlexNet
from .vgg16 import VGG16

MODEL_MAP = {
    "alexnet" : AlexNet,
    "vgg16" : VGG16
}