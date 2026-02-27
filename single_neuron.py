import torch
import numpy as np
import matplotlib.pyplot as plt

# A neuron takes inputs, multiplies by weights, adds a bias, and applies an activation function! Output = activation(weight1 × input1 + weight2 × input2 + ... + bias)

# Manual calcualtion: single seuron
# Input
inputs = torch.tensor([2.0, 3.0])

# Weights
weights = torch.tensor([0.5, 0.3])

# Bias
bias = 0.1

# Compute weighted sum
weighted_sum = weights[0] * inputs[0] + weights[1] * inputs[1] + bias

print("Single Neuron Calculation:")
print(f"Input: {inputs}")
print(f"Weights: {weights}")
print(f"Bias: {bias}")
print()
print(f"Weighted sum = {weights[0]} x {inputs[0]} + {weights[1]} x {inputs[1]} + {bias}")
print(f"Weighted sum = {weighted_sum:.2f}")
print()

# Apply activation (sigmoid)
activation = 1 / (1 + torch.exp(-weighted_sum))
print(f"After activation (sigmoid): {activation:.4f}")
print()
print("This is how a single neuron works!")

# Part1: Initialize a Neuron
# First, let's create a neuron class that can store weights and bias. We'll build it step by step!

# Step1: Create a simple neuron class that just stores weights and bias
class Neuron:
    """Single neuron from scratch - Step 1: Just initialization"""
    def __init__(self, num_inputs):
        # Initialize weights randomly (small values)
        self.weights = torch.randn(num_inputs) * 0.1
        # Initialize bias to 0
        self.bias = torch.tensor(0.0)
    
    def weighted_sum(self, inputs):
        """Calculate: weights . inputs + bias"""
        return torch.dot(self.weights, inputs) + self.bias

    def sigmoid(self, x):
        """Sigmoid activation: 1 / (1 + exp(-x))"""
        return 1 / (1 + torch.exp(-x))
    
    def forward(self, inputs):
        """Forward pass: weighted sum + activation"""
        # Step1: Calculate weighted sum
        weighted_sum = torch.dot(self.weights, inputs) + self.bias
        # Step2: Apply activation
        output = self.sigmoid(weighted_sum)
        return output

# Let's create a neuron and see what it looks like
neuron = Neuron(num_inputs=2)
print("Step 1: Neuron Initialization")
print(f"Number of inputs: 2")
print(f"Weights: {neuron.weights}")
print(f"Bias: {neuron.bias}")
print()
print("Good! Our neuron now has weights and bias initialized.")

# Part2: Calculate Weighted Sum
# weighted_sum = (weights . inputs + bias)
neuron = Neuron(num_inputs=2)
neuron.weights = torch.tensor([0.5, 0.3]) # Set fixed weights for demo
neuron.bias = 0.1

inputs = torch.tensor([2.0, 3.0])
result = neuron.weighted_sum(inputs)

print("Step 2: Weighted Sum Calculation")
print(f"Inputs: {inputs}")
print(f"Weights: {neuron.weights}")
print(f"Bias: {neuron.bias}")
print()
print(f"Weighted sum = weights · inputs + bias")
print(f"              = {neuron.weights} · {inputs} + {neuron.bias}")
print(f"              = {result:.4f}")
print()
print("Great! Now we can calculate the weighted sum.")

# Part3: Add Activation Function
# The activation function makes the neuron non-linear. Let's add sigmoid activation first.
neuron = Neuron(num_inputs=2)
neuron.weights = torch.tensor([0.5, 0.3])  # Set fixed weights for demo
neuron.bias = 0.1

inputs = torch.tensor([2.0, 3.0])

# Step 1: Calculate weighted sum
ws = neuron.weighted_sum(inputs)
print("Step 3: Adding Activation Function")
print(f"1. Weighted sum = {ws:.4f}")

# Step 2: Apply sigmoid
output = neuron.sigmoid(ws)
print(f"2. After sigmoid activation = {output:.4f}")
print()
print("Perfect! Now we have a complete neuron with activation.")

# Part4: Complete Forward Pass
neuron = Neuron(num_inputs=2)
neuron.weights = torch.tensor([0.5, 0.3])  # Set fixed weights for demo
neuron.bias = 0.1

inputs = torch.tensor([2.0, 3.0])
output = neuron.forward(inputs)

print("Step 4: Complete Forward Pass")
print(f"Inputs: {inputs}")
print(f"Weights: {neuron.weights}")
print(f"Bias: {neuron.bias}")
print()
print(f"Output: {output:.4f}")
print()
print("Excellent! Our neuron is complete and working!")

# Test neuron with different inputs
neuron = Neuron(num_inputs=2)
neuron.weights = torch.tensor([0.5, 0.3])
neuron.bias = 0.1

test_inputs = [
    torch.tensor([0.0, 0.0]),
    torch.tensor([1.0, 0.0]),
    torch.tensor([0.0, 1.0]),
    torch.tensor([1.0, 1.0]),
    torch.tensor([2.0, 3.0]),
]

print("Testing neuron with different inputs:")
print(f"Weights: {neuron.weights}, Bias: {neuron.bias}")
print()
print("Input          | Weighted Sum | Output (sigmoid)")
print("-" * 50)

for inp in test_inputs:
    weighted_sum = torch.dot(neuron.weights, inp) + neuron.bias
    output = neuron.forward(inp)
    print(f"{str(inp):14} | {weighted_sum:11.4f} | {output:14.4f}")

# Try Different Activation Functions
# Enhanced neuron with multiple activation functions
class Neuron:
    """Single neuron with multiple activation functions"""
    
    def __init__(self, num_inputs, activation='sigmoid'):
        # Initialize weights randomly (small values)
        self.weights = torch.randn(num_inputs) * 0.1
        # Initialize bias to 0
        self.bias = torch.tensor(0.0)
        self.activation_name = activation
    
    def activate(self, x):
        """Apply activation function"""
        if self.activation_name == 'sigmoid':
            return 1 / (1 + torch.exp(-x))
        elif self.activation_name == 'relu':
            return torch.maximum(torch.tensor(0.0), x)
        elif self.activation_name == 'tanh':
            return torch.tanh(x)
        else:
            return x  # No activation (linear)
    
    def forward(self, inputs):
        """Forward pass: weighted sum + activation"""
        weighted_sum = torch.dot(self.weights, inputs) + self.bias
        output = self.activate(weighted_sum)
        return output

# Test different activation functions
print("Testing different activation functions:")
print("Input = 2.0, Weights = [1.0], Bias = 0.0")
print()

activations = ['sigmoid', 'relu', 'tanh', 'linear']

for act_name in activations:
    neuron = Neuron(num_inputs=1, activation=act_name)
    neuron.weights = torch.tensor([1.0])
    neuron.bias = 0.0
    
    input_val = torch.tensor([2.0])
    weighted_sum = torch.dot(neuron.weights, input_val) + neuron.bias
    output = neuron.forward(input_val)
    
    print(f"{act_name:8s}: weighted_sum = {weighted_sum:.2f} → output = {output:.4f}")