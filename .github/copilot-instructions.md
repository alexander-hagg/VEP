# GitHub Copilot Instructions for Noah-VEP Code Master Project

## Project Overview
This project analyzes the effects of mutations on ENaC (Epithelial Sodium Channel) subunits using machine learning. It involves processing biological sequence data (wildtype and mutant) and training models (Neural Networks, SVM, Regression) to predict mutation effects.

## Domain Context
*   **ENaC (Epithelial Sodium Channel)**: A heterotrimeric ion channel responsible for sodium reabsorption in the kidney and lung. It regulates blood volume and pressure.
*   **Subunits**: The channel consists of three subunits: **Alpha ($\alpha$)**, **Beta ($\beta$)**, and **Gamma ($\gamma$)**.
    *   **$\alpha$**: Essential for pore formation.
    *   **$\beta$ & $\gamma$**: Regulatory subunits. Mutations here (especially in the C-terminus) often lead to pathologies like Liddle Syndrome (hypertension) by preventing channel degradation.
*   **Pathology**:
    *   **Gain-of-function**: Increases Na+ absorption (e.g., Hypertension).
    *   **Loss-of-function**: Decreases Na+ absorption (e.g., Hypotension/Salt-wasting).

## Architecture & Data Flow
1.  **Data Sources**:
    *   `data/mutant_data.csv`: Contains mutation details. **Note**: Uses semicolon `;` delimiter. Key columns: `Species`, `ENaC subunit`, `Modification type`, `AA position`, `New AA`, `Effect`.
    *   `data/wildtype_sequences.json`: Dictionary of wildtype sequences nested by species (e.g., "human", "mouse") and subunit ("alpha", "beta", "gamma").
2.  **Preprocessing** (`src/data_preprocessing.py`):
    *   Applies mutations (substitution, deletion, insertion, stop) to wildtype sequences.
    *   Encodes sequences for model input.
3.  **Modeling**:
    *   `src/nn_model.py`: Defines `VEPNet` (PyTorch MLP) and training logic.
    *   Other models: `svm_model.py`, `regression_model.py`.
4.  **Execution**:
    *   Scripts use `# %%` markers, allowing interactive execution in VS Code.
    *   Notebooks in `notebooks/` likely drive the analysis and model training.

## Coding Conventions
*   **Type Hinting**: STRICTLY use Python type hints for all function arguments and return values. Use `typing` module (e.g., `Optional`, `Union`, `dict[str, str]`).
*   **Runtime Type Checking**: Implement explicit `isinstance` checks at the beginning of functions to validate input types. Raise `TypeError` with informative messages if validation fails.
    ```python
    if not isinstance(variable, expected_type):
        raise TypeError(f"variable is {type(variable)}, but expected expected_type")
    ```
*   **Docstrings**: Include detailed docstrings for all functions and classes, specifying `Parameters` and `Returns`.
*   **Libraries**:
    *   `pandas` for data manipulation.
    *   `torch` (PyTorch) for neural networks.
    *   `Bio` (Biopython) for sequence operations.
    *   `numpy` and `scipy` for numerical operations.

## Critical Workflows
*   **Environment**: The project uses a Mamba environment named `vep`. Ensure this environment is active using mamba activate vep.
*   **Data Loading**: When reading `mutant_data.csv`, always specify `sep=';'`.
    ```python
    df = pd.read_csv('data/mutant_data.csv', sep=';')
    ```
*   **Sequence Encoding**:
    *   **Method**: Integer encoding (1-20 for standard amino acids, 0 for unknown/padding).
    *   **Padding**: Sequences are padded with `0` to the maximum length in the batch.
    *   **Labels**: `loss-of-function`=0, `no-net-effect`=1, `gain-of-function`=2.
*   **Model Training**:
    *   `VEPNet` expects input tensors of `float32` and target tensors of `long` (for classification).
    *   The training function `train_vepnet_model` handles conversion from DataFrame/Series to Tensor.

## Specific Patterns
*   **Mutation Logic**: Mutations are applied based on 1-based indexing (from the CSV) but string manipulation in Python is 0-based. Ensure correct index adjustment (e.g., `position - 1`).
*   **Subunit Selection**: Currently, `generate_mutated_sequences` defaults to using the **alpha** subunit sequence (`wildtype_sequences[species]['alpha']`) as the base for mutations, regardless of the subunit specified in the CSV. Be aware of this when analyzing beta/gamma mutations.
*   **Interactive Scripts**: Scripts are designed to be runnable as cells. Maintain the `# %%` structure when editing or adding new sections.
