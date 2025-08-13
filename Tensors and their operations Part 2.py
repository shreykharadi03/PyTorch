"""
    2. Reading Tensor directly from scratch

"""
import os; os.system('cls' if os.name == 'nt' else 'clear')

# Code to not display backed running files
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2

# Create a Tensor with just ones in column
a = torch.ones(5)
print(a)

b = torch.zeros(5)
print(b)

#We can similarly create Tensor with custom values
c = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
print(c)
# We can also create matrix. Here we are doing it for zeros, can also be done for ones
d = torch.zeros(3, 2)
print(d)

f = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(f)

# 3D Tensor
g = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
print(g)

# Finding shape of tensor
print(f.shape)
print(g.shape)
print(d.shape)

# How to access the element of tensor
print(c[2])
# Get elements at row 1, column 0
print(f[1,1]) 
# We can also use the following
print(f[1],[0])
# Similarly for 3D Tensor

#All elements
print(f[:])
# All elements from index 1 to 2 (inclusive)
print(c[1:3])
#All elemnts  till index 4(exclusive)
print(c[:4])
# first row
print(f[0,:])
# Second Column
print(f[:,1])

# Specify Data type to elements
int_tensor = torch.tensor([[1,2,3],[4,5,6]])
print(int_tensor.dtype)
# What if we change single element to floating value
int_tensor = torch.tensor([[1,2,3], [4.,5,6]])
print(int_tensor.dtype)
print(int_tensor)
#this can be overridden as follows
float_tensor = torch.tensor([[1,2,3], [4.,5,6]])
int_tensor = float_tensor.type(torch.int64)
print(int_tensor.dtype)
print(int_tensor)

# Convert Tensor to/from Numpy array
#Tensor to array
f_numpy = f.numpy()
print(f_numpy) 
# Array to tensor
h = np.array([[8,7,6,5], [4,3,2,1]])
h_tensor = torch.from_numpy(h)
print(h_tensor)

# Arithmetic Operation on Tensors
tensor1 = torch.tensor([[1,2,3], [4,5,6]])
tensor2 = torch.tensor([[-1,2,-3], [4,-5,6]])
#addition
print(tensor1+tensor2)
# We can also use 
print(torch.add(tensor1, tensor2))
# Similarly for Subtraction, Multiplication
# Tensor Multiplication, Elementwise multiplication
print(tensor1 * tensor2)
# Matrix Multiplication
tensor3 = torch.tensor([[1,2],[3,4],[5,6]])
print(torch.mm(tensor1,tensor3))


# Broadcasting - this is helpfull when the size of tensors are not same while doing arithmetic operations
a = torch.tensor([1,2,3])
b = torch.tensor([4])
result = a + b
print("Result of Broadcasting:", result)
# a is a 2D tensor with shape ([1,3])
# and b is a 2D tensor with shape ([3,1])
# when adding a and b, pytorch broadcasts both tensors to the common shape i.e. ([3,3])
a = torch.tensor([[1,2,3]])
b = torch.tensor([[4],[5],[6]])
result = a + b
print(result.shape)
print(result)

# CPU vs GPU Tensor
#tensor_cpu = torch.tensor([[1.0,2.0], [3.0,4.0], [5.0,6.0]], device='cpu')
#tensor_gpu = torch.tensor([[1.0,2.0], [3.0,4.0], [5.0,6.0]], device='cuda')
#uses cpu ram
#tensor_cpu = tensor_cpu * 5
#uses gpu ram
#tensor_gpu = tensor_gpu * 5
# Move GPU tensor to CPU
#tensor_gpu_cpu = tensor_gpu.to(device='cpu')
# Move CPU tensor to GPU
#tensor_cpu_gpu = tensor_cpu.to(device='cuda')

d = torch.tensor([[6,8],[10,12]])
e = torch.tensor([[2],[2]])
k = d * e
print(k.shape)
print(k)