import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import numpy as np


class Linear_QNet(nn.Module):
    # Initialize the network layers
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(
            self.linear1(x)
        )  # Apply ReLU activation to the output of the first layer
        x = self.linear2(x)  # Pass the result through the second linear layer
        return x

    def save(self, file_name="model.pth"):
        model_folder_path = "./model"

        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)

    def load(self, file_name="model.pth"):
        model_folder_path = "./model"
        file_name = os.path.join(model_folder_path, file_name)

        if os.path.exists(file_name):
            self.load_state_dict(torch.load(file_name))
            self.eval()  # Set the model to evaluation mode (important for inference)

        return self


class QTrainer:
    # Initialize the trainer with model, learning rate, and discount factor
    def __init__(self, model, lr, gamma):
        self.lr = lr
        self.gamma = gamma  # discount rate
        self.model = model

        self.optimizer = optim.Adam(
            model.parameters(), lr=self.lr
        )  # optimizer (Adam) for updating model weights

        self.criterion = nn.MSELoss()  # loss function (Mean Squared Error) for training

    def train_step(self, state, action, reward, next_state, done):
        # Convert inputs to numpy arrays and then to PyTorch tensors
        state = np.array(state, dtype=np.float32)
        next_state = np.array(next_state, dtype=np.float32)
        action = np.array(action, dtype=np.int64)
        reward = np.array(reward, dtype=np.float32)

        state = torch.from_numpy(state)
        next_state = torch.from_numpy(next_state)
        action = torch.from_numpy(action)
        reward = torch.from_numpy(reward)

        # Reshape tensors if they are single samples (add a batch dimension)
        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done,)

        # 1. Predict Q values for the current state
        pred = self.model(state)

        target = (
            pred.clone()
        )  # Clone the predicted Q values to create the target Q values
        # Update the target Q value for the action taken
        for idx in range(len(done)):
            Q_new = reward[idx]
            # If the episode is not done, apply the Q-learning update rule
            if not done[idx]:
                # Q_new = reward + gamma * max(predicted Q value for next state)
                Q_new = reward[idx] + self.gamma * torch.max(
                    self.model(next_state[idx])
                )

            # Update the target Q value for the specific action taken
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # 2. Calculate the loss between the target Q values and the predicted Q values

        self.optimizer.zero_grad()  # Zero the gradients
        loss = self.criterion(target, pred)  # Calculate the Mean Squared Error loss
        loss.backward()  # Perform backpropagation to compute gradients

        # 3. Update the model weights using the optimizer
        self.optimizer.step()
