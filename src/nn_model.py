# %%
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.sparse import issparse
from typing import Union, Optional


# %%
class VEPNet(torch.nn.Module):
    """
    VEPNet is a neural network model for classification tasks.

    Attributes:
    - fc1 (torch.nn.Linear): The first fully connected layer.
    - fc2 (torch.nn.Linear): The second fully connected layer.
    - fc3 (torch.nn.Linear): The third fully connected layer, output layer.
    """
    
    def __init__(self, input_size):
        """
        Initialize the VEPNet model.

        Parameters:
        - input_size (int): The size of the input features.
        """
        super(VEPNet, self).__init__()
        if not isinstance(input_size, int):
            raise TypeError(f"input_size is {type(input_size)}, but expected int")
        
        self.fc1 = torch.nn.Linear(input_size, 128)
        self.fc2 = torch.nn.Linear(128, 64)
        self.fc3 = torch.nn.Linear(64, 3)
        
    def forward(self, x):
        """
        Forward pass through the network.

        Parameters:
        - x (torch.Tensor or pandas.DataFrame): The input tensor or DataFrame.

        Returns:
        - torch.Tensor: The output tensor after passing through the network.
        """
        if isinstance(x, pd.DataFrame):
            x = torch.tensor(x.values, dtype=torch.float32)
        elif not isinstance(x, torch.Tensor):
            raise TypeError(f"x is {type(x)}, but expected torch.Tensor or pandas.DataFrame")
        
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# %%
def train_vepnet_model(X: Union[pd.DataFrame, np.ndarray, torch.Tensor, 'scipy.sparse.spmatrix'], 
                       y: Union[pd.Series, np.ndarray, torch.Tensor],
                       learning_rate: Optional[float] = 0.0001, 
                       epochs: Optional[int] = 200, 
                       batch_size: Optional[int] = 64, 
                       random_state: Optional[int] = None) -> torch.nn.Module:
    """
    Train a VEPNet model.

    Parameters:
    - X (pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix): The training input samples.
    - y (pd.Series, np.ndarray, or torch.Tensor): The target values (class labels).
    - learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.0001.
    - epochs (int, optional): The number of epochs to train the model. Defaults to 200.
    - batch_size (int, optional): The batch size for the DataLoader. Defaults to 64.
    - random_state (int, optional): Random seed for reproducibility. Defaults to None.

    Returns:
    - torch.nn.Module: The trained VEPNet model.
    """
    if not isinstance(X, (pd.DataFrame, np.ndarray, torch.Tensor)) and not issparse(X):
        raise TypeError(f"X is {type(X)}, but expected pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix")
    if not isinstance(y, (pd.Series, np.ndarray, torch.Tensor)):
        raise TypeError(f"y is {type(y)}, but expected pd.Series, np.ndarray, or torch.Tensor")
    if not isinstance(learning_rate, (float, int)):
        raise TypeError(f"learning_rate is {type(learning_rate)}, but expected float or int")
    if not isinstance(epochs, int):
        raise TypeError(f"epochs is {type(epochs)}, but expected int")
    if not isinstance(batch_size, int):
        raise TypeError(f"batch_size is {type(batch_size)}, but expected int")
    if random_state is not None and not isinstance(random_state, int):
        raise TypeError(f"random_state is {type(random_state)}, but expected int or None")

    if random_state:
        torch.manual_seed(random_state)

    # Convert X and y to torch.Tensor if they are not already
    # Using float32 for X is a common choice for neural network training to support floating point operations
    if isinstance(X, pd.DataFrame) or issparse(X):
        X = torch.tensor(X.toarray() if issparse(X) else X.values, dtype=torch.float32)
    elif isinstance(X, np.ndarray):
        X = torch.tensor(X, dtype=torch.float32)
    elif isinstance(X, torch.Tensor):
        X = X.float()

    # Using long for y is a common choice for classification tasks to support loss functions
    if isinstance(y, pd.Series):
        y = torch.tensor(y.values, dtype=torch.long)
    elif isinstance(y, np.ndarray):
        y = torch.tensor(y, dtype=torch.long)
    elif isinstance(y, torch.Tensor):
        y = y.long()

    # Create DataLoader
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize the model
    input_size=X.size(dim=1)
    model = VEPNet(input_size)

    # Loss and optimizer
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    return model
