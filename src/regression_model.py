# %%
import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from typing import Optional, Union

# %%
def train_regression_model(X_train: Union[pd.DataFrame, np.ndarray, torch.Tensor, 'scipy.sparse.spmatrix'], 
                           y_train: Union[pd.Series, np.ndarray, torch.Tensor], 
                           sample_weight: Optional[Union[np.ndarray, list]] = None, 
                           C: Optional[float] = 0.01,
                           penalty: Optional[str] = 'l2',
                           solver: Optional[str] = 'newton-cg',
                           max_iter: Optional[int] = 10000, 
                           random_state: Optional[int] = None) -> LogisticRegression:
    """
    Train a logistic regression model.

    Parameters:
    - X_train (pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix): The training input samples.
    - y_train (pd.Series, np.ndarray, or torch.Tensor): The target values (class labels).
    - sample_weight (np.ndarray or list, optional): Individual weights for each sample. Defaults to None.
    - C (float, optional): Inverse of regularization strength. Defaults to 0.01.
    - penalty (str, optional): Used to specify the norm used in the penalization. Defaults to 'l2'.
    - solver (str, optional): Algorithm to use in the optimization problem. Defaults to 'newton-cg'.
    - max_iter (int, optional): The maximum number of iterations. Defaults to 10000.
    - random_state (int, optional): Random seed for reproducibility. Defaults to None.

    Returns:
    - LogisticRegression: The trained logistic regression model.
    """
    if not isinstance(X_train, (pd.DataFrame, np.ndarray, torch.Tensor)) and not issparse(X_train):
        raise TypeError(f"X_train is {type(X_train)}, but expected pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix")
    if not isinstance(y_train, (pd.Series, np.ndarray, torch.Tensor)):
        raise TypeError(f"y_train is {type(y_train)}, but expected pd.Series, np.ndarray, or torch.Tensor")
    if sample_weight is not None and not isinstance(sample_weight, (np.ndarray, list)):
        raise TypeError(f"sample_weight is {type(sample_weight)}, but expected np.ndarray, list or None")
    if not isinstance(C, (int, float)):
        raise TypeError(f"C is {type(C)}, but expected int or float")
    if not isinstance(penalty, str):
        raise TypeError(f"penalty is {type(penalty)}, but expected str")
    if not isinstance(solver, str):
        raise TypeError(f"solver is {type(solver)}, but expected str")
    if not isinstance(max_iter, int):
        raise TypeError(f"max_iter is {type(max_iter)}, but expected int")
    if random_state is not None and not isinstance(random_state, int):
        raise TypeError(f"random_state is {type(random_state)}, but expected int or None")

    # Convert torch.Tensor to np.ndarray
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.numpy()
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.numpy()

    model = LogisticRegression(C=C, penalty=penalty, solver=solver, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    
    return model
