"""Training infrastructure for Sudoku DQN agent."""

import random
from collections import deque
from typing import Tuple

import torch


class ReplayBuffer:
    """Fixed-size buffer to store experience tuples for DQN training.
    
    Stores transitions (state, action, reward, next_state, done) and provides
    random sampling for training. When capacity is reached, oldest transitions
    are automatically dropped (FIFO).
    """
    
    def __init__(self, capacity: int, device: torch.device):
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            device: Device to create tensors on (cuda/mps/cpu)
        """
        self.buffer: deque = deque(maxlen=capacity)
        self.device = device
    
    def push(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool
    ) -> None:
        """Add a transition to the buffer.
        
        Args:
            state: Current state tensor (10, 9, 9)
            action: Action taken (0-728)
            reward: Reward received
            next_state: Next state tensor (10, 9, 9)
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[
        torch.Tensor,  # states
        torch.Tensor,  # actions
        torch.Tensor,  # rewards
        torch.Tensor,  # next_states
        torch.Tensor   # dones
    ]:
        """Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones) as tensors
            - states: (batch_size, 10, 9, 9)
            - actions: (batch_size,)
            - rewards: (batch_size,)
            - next_states: (batch_size, 10, 9, 9)
            - dones: (batch_size,)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Stack states and next_states into batched tensors
        states_tensor = torch.stack(states).to(self.device)
        next_states_tensor = torch.stack(next_states).to(self.device)
        
        # Convert actions, rewards, dones to tensors
        actions_tensor = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device)
        
        return states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)


if __name__ == "__main__":
    # Smoke test
    print("Running ReplayBuffer smoke test...")
    
    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Create buffer
    buffer = ReplayBuffer(capacity=1000, device=device)
    
    # Add some transitions
    for i in range(10):
        state = torch.randn(10, 9, 9)
        action = i * 10
        reward = float(i)
        next_state = torch.randn(10, 9, 9)
        done = i == 9
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer size after 10 pushes: {len(buffer)}")
    assert len(buffer) == 10, "Buffer should contain 10 transitions"
    
    # Sample a batch
    batch_size = 4
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)
    
    print(f"Sampled batch shapes:")
    print(f"  states: {states.shape}")
    print(f"  actions: {actions.shape}")
    print(f"  rewards: {rewards.shape}")
    print(f"  next_states: {next_states.shape}")
    print(f"  dones: {dones.shape}")
    
    assert states.shape == (batch_size, 10, 9, 9), f"Expected states shape (4, 10, 9, 9), got {states.shape}"
    assert actions.shape == (batch_size,), f"Expected actions shape (4,), got {actions.shape}"
    assert rewards.shape == (batch_size,), f"Expected rewards shape (4,), got {rewards.shape}"
    assert next_states.shape == (batch_size, 10, 9, 9), f"Expected next_states shape (4, 10, 9, 9), got {next_states.shape}"
    assert dones.shape == (batch_size,), f"Expected dones shape (4,), got {dones.shape}"
    
    # Test capacity limit
    buffer_small = ReplayBuffer(capacity=5, device=device)
    for i in range(10):
        state = torch.randn(10, 9, 9)
        buffer_small.push(state, i, float(i), state, False)
    
    print(f"Small buffer size after 10 pushes (capacity=5): {len(buffer_small)}")
    assert len(buffer_small) == 5, "Buffer should be capped at capacity"
    
    print("\n✓ All smoke tests passed!")
