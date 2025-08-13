""" Importing all required libraries """
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = all messages, 1 = INFO, 2 = WARNING, 3 = ERROR
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchinfo import summary
from torch.utils.tensorboard import SummaryWriter

import torchvision
from torchvision import datasets
from torchvision.transforms import v2 as transforms
from torchvision.ops import Conv2dNormActivation

from dataclasses import dataclass
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sn

import matplotlib.pyplot as plt
import time
import numpy as np 
import random
import warnings
warnings.filterwarnings("ignore")

from tqdm import tqdm

import pandas as pd
import urllib.request



""" Set Seed for reproducibility """
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

set_seed(42)

# url = "https://www.dropbox.com/s/45jdd8padeyjq6t/10_Monkey_Species.zip?dl=1"
# output_file = "10_Monkey_Species.zip"

# urllib.request.urlretrieve(url, output_file)
# import zipfile

# with zipfile.ZipFile("10_Monkey_Species.zip", 'r') as z:
#     z.extractall()  # Extracts to current directory



""" Dataset and Training Configuration Parameters """
@dataclass(frozen=True)
class TrainingConfig:
    '''Configuration for training'''
    batch_size : int = 32
    num_epochs : int = 50
    learning_rate : float = 1e-4 # It controls how fast the model parameters are updated.

    log_interval : int = 1 # It tells us how often we should log the response
    test_intetrval : int = 1 # It tells us how often you are testing the model
    data_root : int = "./" # It tells where the dataset is stored
    num_workers : int = 0 
    """ Its a the part of dataloader and tells you the number of workers which are involved in loading the data.
    i.e. number of threads involved in loading the data. The more number of workers you have faster the data is loaded. 
    too many workers will overload your system.
    """
    device : str = 'cuda'

# dataset_config = DatasetConfig()
train_config = TrainingConfig()
DEVICE = torch.device('cuda') if torch.cuda.is_available() else "cpu"
print("Available Device :", DEVICE)



""" Loading the custom Datasets """
train_root = r"C:\Users\shrey\Desktop\Pytorch\10_Monkey_Species\training"            # os.path.join("10_Monkey_Species", "training", "training")
val_root = os.path.join(train_config.data_root,r"C:\Users\shrey\Desktop\Pytorch\10_Monkey_Species\validation")

# Now you will use pandas as it is good for CSV(Comma Seperated Values) and other formats specially text format
df = pd.read_csv(r"C:\Users\shrey\Desktop\Pytorch\10_Monkey_Species\monkey_labels.txt", sep=',', header=None)
df.columns = ["Labels", "Latin Name", "Common Name", "Train Images", "Validation Images"]
df['Latin Name'] = df["Latin Name"].str.replace("\t", " ")
df[1:]



""" Dataset Preprocessing """
# Here we know colour mean and colour standard deviation
mean = [0.4368, 0.4336, 0.3294] # mean and std of this Monkey Species dataset 
std = [0.2457, 0.2413, 0.2447]

img_size = (224,224)
preprocess = transforms.Compose(
    [
        transforms.Resize(img_size, antialias=True), # Anti-aliasing is done to get better image
        transforms.ToTensor()
    ]
)

# Normalising the image
common_tranforms = transforms.Compose(
    [
        preprocess,
        transforms.Normalize(mean=mean, std=std)
    ]
)

# Data Augmentation
train_transforms = transforms.Compose(
    [
        preprocess,
        transforms.RandomHorizontalFlip(),
        transforms.RandomErasing(p=0.4),
        transforms.RandomApply([
            transforms.RandomAffine(degrees= (30, 70), translate=(0.1, 0.3), scale=(0.5, 0.75)),
        ], p = 0.1),

        transforms.Normalize(mean=mean, std=std)
    ]
)

# Apply augmentations to the training dataset
train_data = datasets.ImageFolder(root = train_root, transform= train_transforms)

# The validation dataset should have only common transforms like Resize, ToTensor, and Normalise.
val_data = datasets.ImageFolder(root= val_root, transform= common_tranforms)
train_data.classes
print(train_data.class_to_idx)


"""

# To find mean and standard deviation of the dataset.
def get_mean_std(train_loader, img_size(224,224), num_workers=2):

    batch_mean = torch.zero(3)
    batch_mean_sqrd = torch.zero(3)

    for batch_data, _ in train_loader:
        batch_mean += batch_data.mean(dim=(0,2,3)) # E[batch_i]
        batch_mean_sqrd += (batch_data**2).mean(dim=(0,2,3)) # E[batch_i**2]
    
    mean = batch_mean / len(train_loader)

    var = (batch_mean_sqrd / lem(train_looder)) - (mean**2)

    std = var**0.5
    print("mean: {}, std: {}".format(mean, std))
    
    return mean, std

train_data_mean_calc = datasets.ImageFolder(root= train_root, transform = preprocess)
train_loader_mean_calc = DataLoader(train_data_mean_calc, shuffle = True, batch_size = train_config.batch_size)
mean, std = get_mean_std(train_loader_mean_calc)

print("Mean of Dataset:", mean)
print("Std of Dataset:", std)

"""

train_loader = DataLoader(
    train_data,
    shuffle = True,
    batch_size= train_config.batch_size,
    num_workers= train_config.num_workers
    )
val_loader = DataLoader(
    val_data,
    shuffle = False,
    batch_size= train_config.batch_size,
    num_workers= train_config.num_workers
) 

print(len(next(iter(train_loader))))

class_mapping = {

    0: "mantled_howler",
    1: "patas_monkey",
    2: "bald_uakari",
    3: "japanese_macaque",
    4: "pygmy_marmoset",
    5: "white_headed_capuchin",
    6: "silvery_marmoset",
    7: "common_squirrel_monkey",
    8: "black_headed_night_monkey",
    9: "nilgiri_langur"
}

def visualise_images(dataloader, num_images = 20):

    fig = plt.figure(figsize=(10,10))

    # Iterate over the first batch
    images, labels = next(iter(dataloader))
    # print(images.shape)

    num_rows = 4
    num_columns = int(np.ceil((num_images / num_rows)))

    for idx in range(min(num_images, len(images))):
        image, label = images[idx], labels[idx]

        ax = fig.add_subplot(num_rows, num_columns, idx+1, xticks=[], yticks=[])

        image = image.permute(1,2,0)

        # Normalise the images from (0,1) to display

        image = (image - image.min()) / (image.max() - image.min())
        ax.imshow(image, cmap='gray') # remove batch dimension
        ax.set_title(f"{label.item()}: {class_mapping[label.item()]}")

    fig.tight_layout()
    plt.show()

visualise_images(train_loader, num_images= 16)


""" CNN Model implementation """
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()

        self._model = nn.Sequential(
            #-------------------------------Convolutional Layers --------------------------
            #------------------------------------------------------------------------------
            # Con2d Norm Activation Block1: 32 Filters, MaxPool.
            #------------------------------------------------------------------------------
            nn.Conv2d(in_channels= 3, out_channels= 32, kernel_size= 5),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),

            nn.Conv2d(in_channels= 32, out_channels= 32, kernel_size= 3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(kernel_size= 2),

            #-------------------------------Convolutional Layers --------------------------
            #------------------------------------------------------------------------------
            # Con2d Norm Activation Block2: 64,128 Filters, MaxPool, Dropout(p=0.25).
            #------------------------------------------------------------------------------
            nn.LazyConv2d(out_channels= 64, kernel_size= 3), 
            # Here in lazy convoultion layer we don't have to specify the input channels
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),

            nn.LazyConv2d(out_channels= 128, kernel_size= 3),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(kernel_size= 2),

            #-------------------------------Convolutional Layers --------------------------
            #------------------------------------------------------------------------------
            # Con2d Norm Activation Block3: 128,256, 512 Filters, MaxPool.
            #------------------------------------------------------------------------------
            Conv2dNormActivation(in_channels= 128, out_channels= 256, kernel_size= 3), 
            # Here in Conv2dNormActivation all 3 line code in 1st block i.e. Conv2d, BatchNorm2d and MaxPool2d fits in one line code
            
            Conv2dNormActivation(in_channels= 256, out_channels= 256, kernel_size= 3),
            nn.MaxPool2d(kernel_size= 2),

            Conv2dNormActivation(in_channels= 256, out_channels= 512, kernel_size= 3),
            nn.MaxPool2d(kernel_size= 2),

            #---------------------- Feed Forward Layers --------------------
            nn.AdaptiveAvgPool2d(output_size=(3,3)),
            # This layer is used when we want output height and width in specific size and don't have to worry about input

            #------------------------------------
            # Flatten the convolutional features.
            #------------------------------------
            nn.Flatten(),

            #--------------------
            # Classification Head.
            #--------------------
            nn.Linear(in_features = 512*3*3, out_features = 256),
            nn.Linear(in_features = 256, out_features = 10)
    )

    def forward(self,x):
        return self._model(x)
    
model = MyModel()

optimiser = Adam(model.parameters(), lr= train_config.learning_rate)
DEVICE = torch.device("cuda") if torch.cuda.is_available() else "cpu"

logdir = r"C:\Users\shrey\Desktop\Pytorch\runs\80epochs-3.3M_param_dropout"

writer = SummaryWriter(logdir)

dummy_input = (1,3,224,224)
print(summary(model, dummy_input, row_settings=["var_names"], device="cpu")) 


""" Model Training and Evaluation"""
def train(model, train_loader):
    model.train()
    model.to(DEVICE)

    running_loss = 0
    correct_predictions = 0
    total_train_samples = 0

    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimiser.zero_grad()
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        optimiser.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, dim = 1)
        total_train_samples += labels.shape[0]
        correct_predictions += (predicted == labels).sum().item()
    
    train_avg_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct_predictions / total_train_samples
    return train_avg_loss, train_accuracy


def validation(model, val_loader):
    model.eval()
    model.to(DEVICE)

    running_loss = 0
    correct_predictions = 0
    total_val_samples = 0

    for images, labels in tqdm(val_loader, desc="Validation"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        with torch.no_grad():
            outputs = model(images)

        loss = F.cross_entropy(outputs, labels)
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, dim= 1)
        total_val_samples += labels.shape[0]
        correct_predictions += (predicted == labels).sum().item()

    val_avg_loss = running_loss / len(val_loader)
    val_accuracy = 100 * correct_predictions / total_val_samples
    return val_avg_loss, val_accuracy

def main(model, train_loader, val_loader):

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    best_val_acc = 0.0
    best_weights = None

    for epoch in range(train_config.num_epochs):
        train_loss, train_accuracy = train(model, train_loader)
        val_loss, val_accuracy = validation(model, val_loader)

        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(f"Epoch {epoch+1:0>2}/{train_config.num_epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}% - Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

        #Logging metrics to tensorboard
        writer.add_scalar('Loss/train', train_loss)
        writer.add_scalar('loss/val', val_loss)
        writer.add_scalar('Accuracy/train', train_accuracy)
        writer.add_scalar('Accuracy/val', val_accuracy)

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_weights = model.state_dict()
            print(f"Saving best model...")
            torch.save(best_weights, 'best.pt')

    return train_losses, train_accuracies, val_losses, val_accuracies

# train_losses, train_accuracies, val_losses, val_accuracies = main(model, train_loader, val_loader)

# plt.figure(figsize=(12,5))
# plt.subplot(1,2,1)
# plt.plot(range(1, train_config.num_epochs + 1), train_losses, label = "Train Loss")
# plt.plot(range(1, train_config.num_epochs + 1), val_losses, label = "Validation Loss")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()

# plt.subplot(1,2,2)
# plt.plot(range(1, train_config.num_epochs + 1), train_accuracies, label = "Train Accuracy")
# plt.plot(range(1, train_config.num_epochs + 1), val_accuracies, label = "Validation Accuracy")
# plt.xlabel("Epochs")
# plt.ylabel("Accuracy")
# plt.legend()
# plt.show()

""" Saving and Loading Best Model Weights """
model.load_state_dict(torch.load("best.pt"))
model.eval()

""" Inference """
def prediction(model, val_loader):

    model.eval()
    model.to(DEVICE)

    all_images, all_labels = [], []
    all_pred_indicies, all_pred_probs = [], []
    for images, labels in val_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        with torch.inference_mode():
            outputs = model(images)
        
        prob = F.softmax(outputs, dim=1)
        pred_indicies = prob.data.max(dim=1)[1]
        pred_probs = prob.data.max(dim=1)[0]

        all_images.append(images.cpu())
        all_labels.append(labels.cpu())
        all_pred_indicies.append(pred_indicies.cpu())
        all_pred_probs.append(pred_probs.cpu())

    return (torch.cat(all_images).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_pred_indicies).numpy(),
            torch.cat(all_pred_probs).numpy())

def denormalise(image):
    mean_ar = np.array(mean)
    std_ar = np.array(std)
    image = image * std_ar + mean_ar
    return np.clip(image, 0, 1)

def visualise_predictions(sample_images, sample_gt_labels, pred_indicies, pred_probs, num_images = 5):

    fig = plt.figure(figsize = (20,5))

    for i in range(num_images):
        idx = random.randint(0, len(sample_images))
        image = sample_images[idx].transpose(1,2,0) # (C,H,W) ==> (H,W,C)
        label = sample_gt_labels[idx]
        pred_idx = pred_indicies[idx]
        pred_prob = pred_probs[idx]

        image = denormalise(image)

        ax = fig.add_subplot(1, num_images, i+1)
        ax.imshow(image)
        ax.set_title(f"GT: {class_mapping[label]}\n Pred: {class_mapping[pred_idx]} ({pred_prob:.2f})")
        ax.axis('off')

    plt.show()

val_images, val_gt_labels, pred_indicies, pred_probs = prediction(model, val_loader)

visualise_predictions(val_images, val_gt_labels, pred_indicies, pred_probs, num_images= 5)


""" Confusion Matrix """
cm = confusion_matrix(y_true= val_gt_labels, y_pred= pred_indicies)

plt.figure(figsize= [10, 5])
sn.heatmap(cm, annot= True, fmt='d', annot_kws={"size": 14})
plt.xlabel("Predicted")
plt.ylabel("Targets")
plt.title("Confusion Matrix", color = 'gray')
plt.show()