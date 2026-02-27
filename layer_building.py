# Building a Layer from Scratch
# A layer contains multiple neurons! Each neuron in a layer processes the same inputs but with different weights. Let's build a layer from scratch!

import torch
import numpy as np

# A layer is a collection of neurons! All neurons receive the same inputs, but each has its own weights and bias. Output of a layer = vector (one output per neuron).
# Manual Calculation: layer with 2 neurons, 2 inputs each
inputs = torch.tensor([2.0, 3.0])

# Layer weights: 2 neurons x 2 inputs = 2x2 matrix
# Row i = weights for neuron i
weights = torch.tensor([[0.5, 0.3], # Neuron 1 weights
                        [0.2, 0.4]]) # Neuron 2 weights

# Biases: one per neuron
biases = torch.tensor([0.1, 0.2])

print("Layer with 2 neurons, 2 inputs:")
print(f"Inputs: {inputs}")
print(f"Weights shape: {weights.shape} (neurons × inputs)")
print(f"Weights:\n{weights}")
print(f"Biases: {biases}")
print()

# Forward pass: each neuron computes its output
# This is just matrix multiplication
outputs = inputs @ weights.T + biases # weights.T because we need (inputs x weights)

print("Forward pass:")
print(f"Outputs = inputs @ weights.T + biases")
print(f"        = {inputs} @ {weights.T} + {biases}")
print(f"        = {outputs}")
print()

# Apply activation (sigmoid) to each output
activation = torch.sigmoid(outputs)
print(f"After activation (sigmoid): {activation}")

# Show step by step for each neuron
print("\nStep by step for each neuron:")
for i in range(2):
    weighted_sum = torch.dot(weights[i], inputs) + biases[i]
    activated = torch.sigmoid(weighted_sum)
    print(f"Neuron {i+1}: {weights[i]} · {inputs} + {biases[i]} = {weighted_sum:.4f} → {activated:.4f}")

# Part1: Initialize a Layer

#Step 1: Create a simple layer class that just stores weights and biases
class Layer:
    """Layer with multiple neurons - Step 1: Just initialization"""
    def __init__(self, num_inputs, num_neurons):
        # Weight matrix: (num_neurons, num_inputs)
        # Each row is weights for one neuorn
        self.weights = torch.randn(num_neurons, num_inputs) * 0.1
        # Bias vector: one per neuron
        self.biases = torch.randn(num_neurons) * 0.1

    def weighted_sum(self, inputs):
        """Calculate weighted sums for all neurons: inputs @ weights.T + biases"""
        # Matrix multiplication: inputs @ weights.T + biases
        # This computes weighted sum for all neurons at once!
        return inputs @ self.weights.T + self.biases

    def sigmoid(self, x):
        """Sigmoid activation: applied element-wise to all neurons"""
        return torch.sigmoid(x)


# Let's create a layer and see what it looks like
layer = Layer(num_inputs=2, num_neurons=3)

print("Step 1: Layer Initialization")
print(f"Number of inputs: 2")
print(f"Number of neurons: 3")
print(f"Weights shape: {layer.weights.shape} (neurons × inputs)")
print(f"Weights:\n{layer.weights}")
print()
print(f"Biases shape: {layer.biases.shape} (one per neuron)")
print(f"Biases: {layer.biases}")
print()
print("Good! Our layer now has weights and biases for all neurons initialized.")

# Part 2: Calculate weighted sums for all neurons
# Test it
layer = Layer(num_inputs=2, num_neurons=3)
layer.weights = torch.tensor([[0.5, 0.3],   # Neuron 1 weights
                             [0.2, 0.4],    # Neuron 2 weights
                             [0.1, 0.6]])   # Neuron 3 weights
layer.biases = torch.tensor([0.1, 0.2, 0.3])

inputs = torch.tensor([2.0, 3.0])
result = layer.weighted_sum(inputs)

print("Step 2: Weighted Sum Calculation for All Neurons")
print(f"Inputs: {inputs}")
print(f"Weights shape: {layer.weights.shape}")
print(f"Weights:\n{layer.weights}")
print(f"Biases: {layer.biases}")
print()
print(f"Weighted sums = inputs @ weights.T + biases")
print(f"              = {inputs} @ {layer.weights.T} + {layer.biases}")
print(f"              = {result}")
print()
print("Great! Now we can calculate weighted sums for all neurons at once using matrix multiplication!")

# Part 3: Add sigmoid activation function
class Layer:
    """Layer with multiple neurons - Step 3: Add sigmoid activation"""
    
    def __init__(self, num_inputs, num_neurons):
        # Weight matrix: (num_neurons, num_inputs)
        # Each row is weights for one neuron
        self.weights = torch.randn(num_neurons, num_inputs) * 0.1
        # Bias vector: one per neuron
        self.biases = torch.randn(num_neurons) * 0.1
        self.activation_name = activation

    def weighted_sum(self, inputs):
        """Calculate weighted sums for all neurons: inputs @ weights.T + biases"""
        return inputs @ self.weights.T + self.biases
    
    def sigmoid(self, x):
        """Sigmoid activation: applied element-wise to all neurons"""
        return torch.sigmoid(x)

    def activate(self, x):
        """Apply activation function element-wise"""
        if self.activation_name == 'sigmoid':
            return torch.sigmoid(x)
        elif self.activation_name == 'relu':
            return torch.relu(x)
        elif self.activation_name == 'tanh':
            return torch.tanh(x)
        else:
            return x  # No activation (linear)

    def forward(self, inputs):
        """Forward pass: weighted sums + activation"""
        # Step 1: Calculate weighted sums for all neurons
        weighted_sum = inputs @ self.weights.T + self.biases
        # Step 2: Apply activation to all neurons
        output = self.activate(weighted_sum)
        return output


# Test it step by step
layer = Layer(num_inputs=2, num_neurons=3)
layer.weights = torch.tensor([[0.5, 0.3],
                             [0.2, 0.4],
                             [0.1, 0.6]])
layer.biases = torch.tensor([0.1, 0.2, 0.3])

inputs = torch.tensor([2.0, 3.0])

# Step 1: Calculate weighted sums
ws = layer.weighted_sum(inputs)
print("Step 3: Adding Activation Function")
print(f"1. Weighted sums = {ws}")

# Step 2: Apply sigmoid to all neurons
output = layer.sigmoid(ws)
print(f"2. After sigmoid activation = {output}")
print()
print("Perfect! Now we have a complete layer with activation.")

# Part4: Complete Forward Pass
# Test the complete layer
layer = Layer(num_inputs=2, num_neurons=3)
layer.weights = torch.tensor([[0.5, 0.3],
                             [0.2, 0.4],
                             [0.1, 0.6]])
layer.biases = torch.tensor([0.1, 0.2, 0.3])

inputs = torch.tensor([2.0, 3.0])
outputs = layer.forward(inputs)

print("Step 4: Complete Forward Pass")
print(f"Number of inputs: 2")
print(f"Number of neurons: 3")
print(f"Inputs: {inputs}")
print()
print(f"Weights shape: {layer.weights.shape} (neurons × inputs)")
print(f"Weights:\n{layer.weights}")
print()
print(f"Biases: {layer.biases}")
print()
print(f"Outputs: {outputs}")
print(f"Output shape: {outputs.shape} (one output per neuron)")
print()
print("Excellent! Our layer is complete and working!")

# Part5: Test with Single Input
# Test layer with single input
layer = Layer(num_inputs=2, num_neurons=3)

single_input = torch.tensor([1.0, 2.0])
single_output = layer.forward(single_input)

print("Single input:")
print(f"Input: {single_input}")
print(f"Input shape: {single_input.shape}")
print()
print(f"Output: {single_output}")
print(f"Output shape: {single_output.shape} (one output per neuron)")
print()
print("Notice: One input vector produces one output vector with 3 values (one per neuron)!")

# Part5: Test with Batch of Inputs
# Test layer with batch of inputs
layer = Layer(num_inputs=2, num_neurons=3)

# Batch of inputs (3 samples)
batch_inputs = torch.tensor([[1.0, 2.0],
                             [3.0, 4.0],
                             [5.0, 6.0]])

batch_outputs = layer.forward(batch_inputs)

print("Batch of inputs:")
print(f"Input shape: {batch_inputs.shape} (batch_size=3, num_inputs=2)")
print(f"Inputs:\n{batch_inputs}")
print()
print(f"Output shape: {batch_outputs.shape} (batch_size=3, num_neurons=3)")
print(f"Outputs:\n{batch_outputs}")
print()
print("Notice: Layer processes all inputs in batch simultaneously!")
print("Each row of output corresponds to one input in batch.")
print("This is much faster than processing one at a time!")


#Part6: Test different activation functions
print("Testing different activation functions:")
print("Input = [2.0, 3.0], 2 neurons")
print()

activations = ['sigmoid', 'relu', 'tanh', 'linear']

for act_name in activations:
    layer = Layer(num_inputs=2, num_neurons=2, activation=act_name)
    layer.weights = torch.tensor([[1.0, 0.5],
                                 [0.5, 1.0]])
    layer.biases = torch.tensor([0.0, 0.0])
    
    input_val = torch.tensor([2.0, 3.0])
    weighted_sum = input_val @ layer.weights.T + layer.biases
    output = layer.forward(input_val)
    
    print(f"{act_name:8s}: weighted_sums = {weighted_sum} → outputs = {output}")
