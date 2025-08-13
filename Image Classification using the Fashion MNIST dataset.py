import torch
# importing neural network module from pytorch to define model architectures
from torch import nn
# Importing functional utilities from pytorch for activation functions, loss functions, etc.
import torch.nn.functional as F
# Importing Pytorch's optimization module for training the model
import torch.optim as optim
# Importing the summary function from torchinfo to display model architecture details
from torchinfo import summary
# Importing torchvision for handling image datasets and transformations
import torchvision
""" Importing datasets and tensforms modules from torchvision
    Datasets: provides access to common datasets such as MNIST, CIFAR-10, etc.
    Transforms : Used for data preprocessing (e.g. - normalisation , augmentation)
"""
from torchvision import datasets, transforms

# Importing matplotlib for visualisation(e.g. plotting loss curves, images confusion matrix, etc.)
import matplotlib.pyplot as plt
# Importing numpy for numerical operations, including array manipulations and mathematical operations
import numpy as np
# Importing random for generating random numbers (used in data suffering, random sampling, etc.)
import random
# Importing time module to measure execution time of operations(useful for performance evaluations)
import time

# Setting up the seeds
def set_seeds():
    """
    Sets a fixed seed value for reproducibility across multiple libraries (random,numpy etc.)
    This ensure that model training and results remain consistent across mupliple runs.
    """
    # define a fixed seed value for reproducibility.
    SEED_VALUE = 42

    # Set seed for python's built-in random module.
    random.seed(SEED_VALUE)

    # Set seed for numpy to ensure reproducibility in operations involving randomness
    np.random.seed(SEED_VALUE)

    # Set seed for Pytorch to ensure consistent initialisation of weights and other stochastic process
    torch.manual_seed(SEED_VALUE)

    # If cuda is available,set additional seed to control randomness in GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED_VALUE) # Set seed for single GPU operations
        torch.cuda.manual_seed_all(SEED_VALUE) # Set seed for multi-GPU operations
        #Ensures deteministic behavior of cuDNN operations
        torch.backends.cudnn.deterministic = True
        # Enabling cuDNN benchmarking mode can improve training speed for fixed input sizes
        torch.backends.cudnn.benchmark = True
        print('Hello')

# Call the function to set the seeds before training to ensure reproducibility
set_seeds()

"""
Transform Class : When we load in the image, image will need to be transformed in certain ways.
so that it is appropriate for training as well as evaluation
"""
# step 1 : Download the training set without normalisation
raw_transform = transforms.Compose([transforms.ToTensor()])
# Loading the Fashion Mnist Dataset
train_set_raw = datasets.FashionMNIST(root= 'F_MNIST_data', download = True, train = True, transform=raw_transform)
 
# Step 2: Compute mean and std from the training set
all_pixels = torch.cat([img.view(-1) for img, _ in train_set_raw ])
mean = all_pixels.mean().item() # Mean take care of brightness 
std = all_pixels.std().item() # Std takecare of contrast 

print(f"Computed Mean: {mean:.4f}, Computed Std: {std:.4f}")

# Step 3 : Define the new transform using the computed mean and std
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((mean,), (std,))
])

# Step 4: Reload datasets with proper normalisation 
train_set = datasets.FashionMNIST(root='F_MNIST_data', download= True, train= True, transform= transform)
val_set = datasets.FashionMNIST(root='F_MNIST_data', download= True, train= False, transform= transform)

print("Total Train Images: ", len(train_set))
print("Total Val Images: ", len(val_set))

# Defining data loaders for training and testing datasets
train_loader = torch.utils.data.DataLoader(train_set, shuffle= True, batch_size= 64)
val_loader = torch.utils.data.DataLoader(val_set, shuffle= False, batch_size= 64)

# Class to idx mapping
class_mapping = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}


"""

DATA VISUALISATION

"""
def visualise_images(trainloader, num_images= 20):
    """
    Function to visualise a batch of images from the training loader.

    Parameters:
    trainloader : DataLoader
        PyTorch DataLoader containing training images and labels.
    num_images : int, optional
        The number of images to display(default is 20)
    """
    fig = plt.figure(figsize= (10, 10)) # Create a figure with fix size

    # Retrieve the first batch of images and labels from the trainloader
    images, labels = next(iter(trainloader))

    # Define the numbers of rows and calculate columns dynamically for subplots
    num_rows = 4 # fixed number of rows for the grid
    num_cols = int(np.ceil(num_images / num_rows)) # Calculate required columns
    
    # Loop through the images up to the specified numbers
    for idx in range(min(num_images, len(images))):
        image, label = images[idx], labels[idx] # Extracts individual image and label

        # Create a subplot for each image
        ax = fig.add_subplot(num_rows, num_cols, idx+1, xticks= [], yticks= [])
        
        # Display the image, ensuring grayscale images are displayed correctly
        ax.imshow(np.squeeze(image), cmap='gray')

        # Set the title to show the label and its corresponding class name 
        ax.set_title(f"{label.item()}:{class_mapping[label.item()]}")
    # Adjust Subplot layout for better spacing
    fig.tight_layout()

    #Display the complete figure with all images
    plt.show()

# Defining data loaders for training and testing datasets
visualise_images(train_loader, num_images=16) # Call the function with train_loader

class MLP(nn.Module):

    """
    A Multi-Layer Perceptron (MLP) model for Classification tasks.

    This MLP consists of five fully connected layers with batch normalisation,
    ReLU activation function and dropout for regulaisation.
    """
    def __init__(self, num_classes):

        """
        Initialises the MLP model with the given number of output classes.

        Parameters:
        num_classes : int
            The number of output classes for classification.
        """
        super().__init__()

        # Fully connected layers with decreasing number of neurons
        self.fc0 = nn.Linear(784, 512) # Input layer: 784 (28x28 flattened) -> 512 neurons
        self.bn0 = nn.BatchNorm1d(512) # Batch normalisation for stability

        self.fc1 = nn.Linear(512, 256) # Hidden layer: 512 -> 256 neurons
        self.bn1 = nn.BatchNorm1d(256)

        self.fc2 = nn.Linear(256, 128) # Hidden layer: 256 -> 128 neurons
        self.bn2 = nn.BatchNorm1d(128)

        self.fc3 = nn.Linear(128, 64) # Hidden layer: 128 -> 64 neurons
        self.bn3 = nn.BatchNorm1d(64)

        self.fc4 = nn.Linear(64, num_classes) # Output layer: 64 -> num_classes neurons

        # Dropout layer to reduce overfitting (p=0.3 means 30% dropout)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        """
        Forward Pass through the network.

        Paramenter:
        x: torch.Tensor 
            Log-probability of each class(after applying log_softmax).
        """
        # Flattern the input tensor from (batch size, 1,28,28) to (batch size, 784)
        x = x.view(x.shape[0], -1) # Reshaping for the compatibility with fully connected layers

        # First fully connected layer: Linear -> BatchNorm -> ReLU -> Dropout
        x = F.relu(self.bn0(self.fc0(x)))
        x = self.dropout(x) # Apply dropout

        # Second fully connected layer: Linear -> BatchNorm -> ReLU
        x = F.relu(self.bn1(self.fc1(x)))

        # Third fully connected layer: Linear -> BatchNorm -> ReLU -> Dropout
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x) # Apply dropout

        # Fourth fully connected layer: Linear -> BatchNorm -> ReLU
        x = F.relu(self.bn3(self.fc3(x)))

        # Output layer: Linear -> Softmax (for Classification)
        x = F.log_softmax(self.fc4(x), dim = 1) # Log probalility for each class

        return x
# Instantiate the model with 10 output classes(e.g., for MNIST)
mlp_model = MLP(num_classes=10)

# A dummy input size of (B,C,H,W) = (1,1,28,28) is passed.
print(summary(mlp_model,  input_size= (1,1,28,28), row_settings = ["var_names"]))
# Display the model summary.

# Training configuration
# Define the loss function 
criterion = F.nll_loss # Negative Log Likelihood loss, commonly use for classification tasks

# Define optimizer
optimiser = optim.Adam(mlp_model.parameters(), lr= 1e-2) # Adam optimizer with a learning rate of 0.01

# Number of epochs for training
num_epochs = 40 # The model will train for 40 complete passes over the dataset

# Select the device for computation (GPU is available, otherwise CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" # Automatically chooses the best available hardware

def train(model, trainlaoder, criterion, optimiser, DEVICE):
    """
    Train the given model for one epoch using the provided training data.

    Parameters:
    model = nn.Module 
        The neural network model to be trained.
    trainloader = Dataloader 
        Dataloader contain the training dataset.
    criterion = Function
        Loss function used to optimisation (e.g. Negative log livelihood Loss).
    optimizer = torch.optim.Optimiser
        Optimizer used to updating the weights (e.g. Adam, SGD).
    DEVICE = str
        Device to run the training on cuda or cpu

    Returns:
    avg_loss : float
        The average taining loss over the entire dataset.
    accuracy : float 
        The percentage of correctly classified samples in the training set.
    """
    # set model in training mode
    model.train()

    # Move model to specified device(GPU/ CPU)
    model.to(DEVICE)

    # Initialise varaibles to track loss and accuracy
    running_loss = 0 # Accumulates the total loss for averaging
    correct_predictions = 0 # Count the number of correct predictions
    total_samples = 0 # Tracks the total number of processed samples

    #Iterate over the training dataset
    for images, labels in trainlaoder:
        # Move images and labels to specified device 
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # Reset gradients to prevent accumulation of previous batches
        optimiser.zero_grad()

        # Forward pass: Get model predictions
        outputs = model(images)
        
        # Compute the loss between predictions and ground truth labels
        loss = criterion(outputs, labels)

        # Backpropagation : Compute gradients
        loss.backward()

        # Update model weights using optimiser
        optimiser.step()

        # Accumulate loss for averaging
        running_loss += loss.item()

        # Get the prediction class with the highest probability
        _, predicted = torch.max(outputs.data, dim = 1)

        # Update total sample count
        total_samples += labels.size(0)

        # Count correctly predicted samples
        correct_predictions += (predicted == labels).sum().item()

    # Compute average loss across all batches
    avg_loss = running_loss / len(trainlaoder)

    # Compute training accuracy as a percentage
    accuracy = 100 * correct_predictions / total_samples

    return avg_loss, accuracy # Return loss and accuracy after one training epoch


def validation(model, val_laoder, criterion, DEVICE):
    """
    Evaluates the given model on the validation dataset.

    Parameters:
    model = nn.Module 
        The trained neural network model to be evaluated.
    val_loader = Dataloader 
        Dataloader containing the validation dataset.
    criterion = Function
        Loss function used to measuare model performance (e.g. Negative log livelihood Loss).
    DEVICE = str
        Device to run the validation on cuda or cpu

    Returns:
    avg_loss : float
        The average validation loss over the dataset.
    accuracy : float 
        The percentage of correctly classified samples in the validation set.
    """
    # set model in validation mode (disables dropout, batch norm behaves differently)
    model.eval()

    # Move model to specified device(GPU/ CPU)
    model.to(DEVICE)

    # Initialise varaibles to track loss and accuracy
    running_loss = 0 # Accumulates the total loss for averaging
    correct_predictions = 0 # Count the number of correct predictions
    total_samples = 0 # Tracks the total number of processed samples

    # Disable gradient computation to save memory and speed up inference
    with torch.no_grad():
        #Iterate over the validation dataset
        for images, labels in val_laoder:
            # Move images and labels to specified device 
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Forward pass: Get model predictions
            outputs = model(images)
            
            # Compute the loss between predictions and ground truth labels
            loss = criterion(outputs, labels)

            # Accumulate loss for averaging
            running_loss += loss.item()

            # Get the prediction class with the highest probability
            _, predicted = torch.max(outputs.data, dim = 1) # (B, class_id)

            # Update total sample count
            total_samples += labels.size(0)

            # Count correctly predicted samples
            correct_predictions += (predicted == labels).sum().item()

    # Compute average loss across all batches
    avg_loss = running_loss / len(val_laoder)

    # Compute training accuracy as a percentage
    accuracy = 100 * correct_predictions / total_samples

    return avg_loss, accuracy # Return loss and accuracy after one training epoch

def main(model, trainloader, val_loader, epochs = 5, DEVICE = "cuda"):
    """
    Trains and validates the given model over multiple epochs and plot the results.

    Parameters:
    model : nn.Module 
        The neural network model to be trained and validated.
    trainloader : Dataloader 
        Dataloader contain the training dataset.
    val_loader : Dataloader 
        Dataloader containing the validation dataset.
    epochs : int, optional
        Number of epochs to train the model (default is 5). 
    DEVICE : str
        Device to run the validation on cuda or cpu.
    """

    # Lists to store the loss and accuracy values for plotting
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    # Training loops for multiple epochs
    for epoch in range(epochs):
        #Train the model for one epoch
        train_loss, train_accuracy = train(model, trainloader, criterion, optimiser, DEVICE)

        # Validate the model after training
        val_loss, val_accuracy = validation(model, val_loader, criterion, DEVICE)

        # Store losses and accuracies for analysis
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        # Print training progress for each epoch
        print(f"Epoch {epoch+1:0>2} / {epochs} - Train loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}% - Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

    # Plot training and validation loss
    plt.figure(figsize = (12, 5))

    # Subplot 1: Loss over epochs
    plt.subplot(1,2,1)
    plt.plot(range(1, epochs +1), train_losses, label = 'Train Loss', marker = 'o')
    plt.plot(range(1, epochs +1), val_losses, label = 'Validation Loss', marker = 's')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()

    # Subplot 1: Accuray over epochs
    plt.subplot(1,2,2)
    plt.plot(range(1, epochs +1), train_accuracies, label = 'Train Accuracy', marker = 'o')
    plt.plot(range(1, epochs +1), val_accuracies, label = 'Validation Accuracy', marker = 's')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy')
    plt.legend()

    # Display the plots
    plt.show()

# Define data loaders for training and testing datasets
main(mlp_model, train_loader, val_loader, epochs = num_epochs, DEVICE = DEVICE)

# Retrieve a batch of images and ground truth labels from the validation dataloader
images, gt_labels = next(iter(val_loader))

# Randomly select an index from the batch 
rand_idx = random.choice(range(len(images)))

# display the randomly selected image
plt.imshow(images[rand_idx].squeeze(), cmap='gray') # Squeeze removes extra dimensions for gray scale images

# Set the title with the corresponding ground truth label
plt.title('Ground truth label:' + str(int(gt_labels[rand_idx])), fontsize=12)

#Remove axis ticks for better visualisation
plt.axis('off')

# Show the image 
plt.show()

# Set the model to evaluation mode (disables dropout and changes the batch norm behaviour)
mlp_model.eval()

# Disabling gradient computation for efficiency during inference
with torch.no_grad():
    # Perform a forward pass with the selected batch of images on the specified device
    batch_outputs = mlp_model(images.to(DEVICE))

# Compute softmax probabilities for each class in the batch
prob_score_batch = batch_outputs.softmax(dim=1).cpu() # Move to cpu for easier processing

# Extract the probalility distribution for the randomly selected test image
prob_score_test_image = prob_score_batch[rand_idx]

# Get the predicted class ID (index of the highest probability)
pred_cls_id = prob_score_test_image.argmax()

print("Predictions for the each class on the test image:\n")

# Iterate over all class probabilities and print them
for idx, cls_prob in enumerate(prob_score_test_image):
    if idx == pred_cls_id:
        print(f"\033[1mClass: {idx} - {class_mapping[idx]}, Probability: {cls_prob:.3f}\033[0m")
    else:
        print(f"Class: {idx} - {class_mapping[idx]}, Probability: {cls_prob:.3f}")


"""
Confusion Matrix
"""

# Importing the confusion matrix fuction from scikit-learn to evaluate classification performance
from sklearn.metrics import confusion_matrix

# Importing seaborn, a statistical data visualisation library, to create a heatmap for the cofusion matrix
import seaborn as sn

def prediction_batch(model, batch_inputs):
    """
    Perform batch prediction using a trained model.

    Parameters:
    model : nn.Module
        The trained neural network for inference
    batch_inputs : torch.Tensor
        The batch of input data for which predictions are to be made.
    
    Return:
    torch.Tensor
        A tensor containing the predicted class indices for each input sample in the batch.
    """

    # Set the model in evaluation mode (Disables dropout, batch norm behaves differently)
    model.eval()
    # perform forward pass to get raw model outputs (logits)
    batch_outputs = model(batch_inputs)

    # Disabling gradient computation for efficiency during inference
    with torch.no_grad():
        # Convert logits to probabilities using softmax along the class dimension
        batch_probs = batch_outputs.softmax(dim=1) # Softmax for class dimension

    # Get the predicted class index for each sample (the class with the highest probability)
    batch_cls_ids = batch_probs.argmax(dim=1)

    # Move the predictions to cpu for easier acess
    return batch_cls_ids.cpu()

# Lists to store ground truth labels and model predictions
val_target_labels = []
val_predicted_labels = []

# Iterate over the validation dataset in batches
for image_batch, target_batch in val_loader:
    image_batch = image_batch.to(DEVICE)

    # Get model predictions for the current batch
    batch_pred_cls_id = prediction_batch(mlp_model, image_batch)

    # Store the predicted class labels 
    val_predicted_labels.append(batch_pred_cls_id)

    # Store the ground truth labels (target labels)
    val_target_labels.append(target_batch)

# Convert the list of tensor into single tensor, then into a NumPy array
val_target_labels = torch.cat(val_target_labels).numpy() # ground truth labels
val_predicted_labels = torch.cat(val_predicted_labels).numpy() # Predicted labels

# Compute the confusion matrix
cm = confusion_matrix(y_true=val_target_labels, y_pred=val_predicted_labels)

# Set figure for better visibility
plt.figure(figsize=[15, 8])

# Plot the confusion matrix as a heatmap using Seaborn
sn.heatmap(cm, annot=True, fmt='d', annot_kws={"size":14}, cmap='Blues')

# Label the axes
plt.xlabel("Predicted", fontsize=14)
plt.ylabel("Actual", fontsize=14)
plt.title("Confusion Matrix", color='gray', fontsize= 16)

plt.show()