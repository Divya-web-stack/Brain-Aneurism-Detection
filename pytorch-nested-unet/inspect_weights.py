import torch
import os

# --- 1. SET THE PATH TO YOUR SAVED MODEL ---
# The model name is based on your train.py script's settings
model_name = 'NestedUnetWithClassifier_multitask'
model_path = os.path.join('models', model_name, 'model.pth')


def inspect_model_weights(path):
    """
    Loads a .pth file and prints information about its parameters.
    """
    if not os.path.exists(path):
        print(f"Error: Model file not found at '{path}'")
        print("Please make sure you have trained the model and the file exists.")
        return

    print(f"=> Loading learned parameters from: {path}\n")
    
    # Load the state_dict from the file
    # We use map_location='cpu' to ensure it works even without a GPU
    learned_parameters = torch.load(path, map_location=torch.device('cpu'))

    print("--- Layers in the Model ---")
    # Print the names of all the layers that have learned parameters
    for param_name in learned_parameters.keys():
        # Get the tensor for the current parameter
        tensor = learned_parameters[param_name]
        # Print the layer name and the size of its parameter tensor
        print(f"Layer: {param_name:<50} Shape: {tensor.shape}")

    print("\n-----------------------------------\n")

    # Example: Look at the size of the parameters for a specific layer
    # Let's inspect the very first convolutional layer in the NestedUNet body
    first_layer_key = 'nested_unet.conv0_0.conv1.weight'
    if first_layer_key in learned_parameters:
        first_layer_weights = learned_parameters[first_layer_key]
        print(f"Example Inspection:")
        print(f"Shape of the weights for '{first_layer_key}': {first_layer_weights.shape}")
        print("This means it has 32 filters, each looking at 1 input channel, with a kernel size of 3x3.")

if __name__ == '__main__':
    inspect_model_weights(model_path)
