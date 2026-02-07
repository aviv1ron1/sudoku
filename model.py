import torch
import torch.nn as nn


class SudokuDQN(nn.Module):
    """
    Deep Q-Network for Sudoku solving.
    
    Architecture:
    - Input: (batch, 10, 9, 9) one-hot encoded board
    - 4 Conv2d layers with ReLU activations (receptive field grows to 9x9)
    - Flatten and 2 fully connected layers
    - Output: (batch, 729) Q-values for all possible actions
    """
    
    def __init__(self):
        super(SudokuDQN, self).__init__()
        
        # Convolutional layers - each with 3x3 kernel and padding=1
        # Receptive field grows: 3x3 -> 5x5 -> 7x7 -> 9x9
        self.conv1 = nn.Conv2d(10, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        
        # Activation function
        self.relu = nn.ReLU()
        
        # Fully connected layers
        # After conv layers: (batch, 64, 9, 9) -> flatten to (batch, 5184)
        self.fc1 = nn.Linear(64 * 9 * 9, 729)
        self.fc2 = nn.Linear(729, 729)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch, 10, 9, 9)
        
        Returns:
            Q-values tensor of shape (batch, 729)
        """
        # Convolutional layers with ReLU activations
        x = self.relu(self.conv1(x))  # (batch, 64, 9, 9)
        x = self.relu(self.conv2(x))  # (batch, 128, 9, 9)
        x = self.relu(self.conv3(x))  # (batch, 128, 9, 9)
        x = self.relu(self.conv4(x))  # (batch, 64, 9, 9)
        
        # Flatten
        x = x.view(x.size(0), -1)  # (batch, 5184)
        
        # Fully connected layers
        x = self.relu(self.fc1(x))  # (batch, 729)
        x = self.fc2(x)              # (batch, 729)
        
        return x


if __name__ == "__main__":
    # Smoke test: instantiate model and verify output shape
    print("Running smoke test for SudokuDQN...")
    
    model = SudokuDQN()
    print(f"Model instantiated successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Create random input tensor
    batch_size = 1
    input_tensor = torch.randn(batch_size, 10, 9, 9)
    print(f"Input shape: {input_tensor.shape}")
    
    # Forward pass
    output = model(input_tensor)
    print(f"Output shape: {output.shape}")
    
    # Verify output shape
    expected_shape = (batch_size, 729)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    
    print("✓ Smoke test passed: output shape is correct (1, 729)")
