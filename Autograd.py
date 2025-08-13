import torch
import matplotlib.pyplot as plt

"""
Forward Propagation : Computes the model's output by passing the input data through the network layers. It is often called Forward pass

Backward Propagation : Calculates the gradients of the loss w.r.t the model's parameters using the chain rule, enabling parameter updates to minimize the loss.

"""
#create tensors with requires_grad = True
x = torch.tensor([2.0, 5.0], requires_grad=True)
y = torch.tensor([3.0, 7.0], requires_grad=True)
# If we want to do gradient computation we need to put leaf node i.e. requires_grad = True
# Reason for this is that it requires to much computation power and memory to do this
#Perform some operations
z = x*y + y**2
# as this layer is internal it will not store the value of z. because it uses internal memory
# To get the value of z gradient we should write below code
# z.retain_grad() # By default intermediate layer weight updation is not shown.

# Calculate the gradients
z_sum = z.sum().backward() # This backward function works only on scaler quantities. because it don't know how to sum up vector quantities.
# Thats why we use sum(). it converts vector quantities into scaler quantities.
print(f"Gradient of x: {x.grad}")
print(f"Gradient of y: {y.grad}")
print(f"Gradient of z: {z.grad}")
print(f"Result of the operation: z = {z.detach()}") 
# Detach() fuction is used to create new tensor that share storage with the original tensor but without tracking the operations. 
# Lets detach z from computation graph
print("Before detaching z from computation : ", z.requires_grad)
z_det = z.detach()
print("After detaching z from computation : ", z_det.requires_grad)

# To visualise the data we will use torchviz
from torchviz import make_dot
# Visualize the computational graph
dot = make_dot(z, params = {"x":x, "y":y, "z":z})
dot.render("grad_computation_graph", format='png')
img = plt.imread("grad_computation_graph.png")
plt.imshow(img)
plt.axis('off')
plt.show()