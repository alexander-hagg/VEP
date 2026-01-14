# %%
import pandas as pd
import numpy as np
import torch
from scipy.sparse import issparse
from sklearn.svm import SVC
from typing import Optional, Union

# %%
def train_svm_model(X_train: Union[pd.DataFrame, np.ndarray, torch.Tensor, 'scipy.sparse.spmatrix'], 
                    y_train: Union[pd.Series, np.ndarray, torch.Tensor], 
                    C: Optional[float] = 100.0,
                    kernel: Optional[str] = 'rbf',
                    degree: Optional[int] = 3,
                    gamma: Optional[Union[str, float]] = 'auto',
                    coef0: Optional[float] = 0.0,
                    max_iter: Optional[int] = 10000, 
                    random_state: Optional[int] = None) -> SVC:
    """
    Train an SVM model.

    Parameters:
    - X_train (pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix): The training input samples.
    - y_train (pd.Series, np.ndarray, or torch.Tensor): The target values (class labels).
    - C (float, optional): Regularization parameter. Defaults to 100.0.
    - kernel (str, optional): Specifies the kernel type to be used in the algorithm. Defaults to 'rbf'.
    - degree (int, optional): Degree of the polynomial kernel function ('poly'). Ignored by all other kernels. Defaults to 3.
    - gamma (str or float, optional): Kernel coefficient for 'rbf', 'poly', and 'sigmoid'. Defaults to 'auto'.
    - coef0 (float, optional): Independent term in kernel function. It is only significant in 'poly' and 'sigmoid'. Defaults to 0.0.
    - max_iter (int, optional): The maximum number of iterations. Defaults to 10000.
    - random_state (int, optional): Random seed for reproducibility. Defaults to None.

    Returns:
    - SVC: The trained SVM model.
    """
    if not isinstance(X_train, (pd.DataFrame, np.ndarray, torch.Tensor)) and not issparse(X_train):
        raise TypeError(f"X_train is {type(X_train)}, but expected pd.DataFrame, np.ndarray, torch.Tensor, or scipy.sparse.spmatrix")
    if not isinstance(y_train, (pd.Series, np.ndarray, torch.Tensor)):
        raise TypeError(f"y_train is {type(y_train)}, but expected pd.Series, np.ndarray, or torch.Tensor")
    if not isinstance(C, (int, float)):
        raise TypeError(f"C is {type(C)}, but expected int or float")
    if not isinstance(kernel, str):
        raise TypeError(f"kernel is {type(kernel)}, but expected str")
    if not isinstance(degree, int):
        raise TypeError(f"degree is {type(degree)}, but expected int")
    if not isinstance(gamma, (str, float)):
        raise TypeError(f"gamma is {type(gamma)}, but expected str or float")
    if not isinstance(coef0, (int, float)):
        raise TypeError(f"coef0 is {type(coef0)}, but expected int or float")
    if not isinstance(max_iter, int):
        raise TypeError(f"max_iter is {type(max_iter)}, but expected int")
    if random_state is not None and not isinstance(random_state, int):
        raise TypeError(f"random_state is {type(random_state)}, but expected int or None")

    # Convert torch.Tensor to np.ndarray
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.numpy()
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.numpy()

    model = SVC(C=C, kernel=kernel, degree=degree, gamma=gamma, coef0=coef0, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    
    return model