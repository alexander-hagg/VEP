# %%
# Import necessary libraries
import numpy as np
import pandas as pd
import typing
from Bio import pairwise2
from typing import Optional

# %%
def apply_mutation(row: pd.Series,
                   sequence: str
                   ) -> str:
    """
    Applies a mutation to the given sequence based on the mutation details in the row.

    Parameters:
    - row (pd.Series): A pandas Series containing mutation details.
    - sequence (str): The original sequence to apply the mutation to.

    Returns:
    - str: The mutated sequence.
    """
    if not isinstance(row, pd.Series):
        raise TypeError(f"row is {type(row)}, but expected pd.Series")
    if not isinstance(sequence, str):
        raise TypeError(f"sequence is {type(sequence)}, but expected str")
    
    modification_type = row['Modification type']
    position = int(row['AA position'])
    new_aa = row['New AA']

    if modification_type == 'substitution':
        sequence = sequence[:position - 1] + new_aa + sequence[position:]
    elif modification_type == 'deletion':
        sequence = sequence[:position - 1] + sequence[position:]
    elif modification_type == 'insertion':
        sequence = sequence[:position] + new_aa + sequence[position:]
    elif modification_type == 'stop':
        sequence = sequence[:position - 1]
    return sequence

# %%
def data_to_encoded_sequences(df: pd.DataFrame,
                              wildtype_sequences: dict[str, dict[str, str]]
                              ) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate encoded sequences and corresponding labels from mutation data and wildtype sequences.

    Parameters:
    - df (pd.DataFrame): The input data containing mutation details.
    - wildtype_sequences (dict[str, dict[str, str]]): A dictionary of wild type sequences.

    Returns:
    - tupel(pd.DataFrame, pd.Series): The encoded sequences and corresponding labels.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")
    if not isinstance(wildtype_sequences, typing.Mapping|pd.DataFrame):
        raise TypeError(f"wildtype_sequences is {type(wildtype_sequences)}, but expected dict[str, dict[str, str]]")

    # Generate mutated sequences
    generate_mutated_sequences_results = generate_mutated_sequences(df, wildtype_sequences)
    mutated_sequences = generate_mutated_sequences_results.get('mutated_sequences')
    labels = generate_mutated_sequences_results.get('labels')

    # Encode sequences
    encoded_sequences = encode_sequences(mutated_sequences)

    # Padding sequences to the same length for tensor conversion
    max_length = max(len(seq) for seq in encoded_sequences)
    padded_sequences = [seq + [0] * (max_length - len(seq)) for seq in encoded_sequences]

    # Convert to pandas DataFrame and Series
    X = pd.DataFrame(padded_sequences)
    y = pd.Series(list(labels.values()))

    return X, y

# %%
def encode_columns(df: pd.DataFrame,
                   columns: list[str]
                   ) -> pd.DataFrame:
    """
    Encodes specified columns of a DataFrame using ordinal encoding.
    
    Parameters:
    - df (pd.DataFrame): The DataFrame containing the data to encode.
    - columns (list[str]): A list of column names to encode.
    
    Returns:
    - pd.DataFrame: The DataFrame with specified columns encoded.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")
    if not all(isinstance(column, str) for column in columns):
        raise TypeError(f"columns is {type(columns)}, but expected list[str]")
    if not all(column in df.columns for column in columns):
        raise ValueError("All column names must be present in the DataFrame columns.")
    
    # Copy the DataFrame to avoid modifying the original
    result = df.copy()
    
    # Encode each specified column
    for column in columns:
        result[column], _ = pd.factorize(df[column])
    
    return result

# %%
def encode_sequences(mutated_sequences: dict[str, str]) -> list[list[int]]:
    """
    Encodes the mutated sequences into a list of integers, representing each amino acid.

    Parameters:
    - mutated_sequences (dict[str, str]): A dictionary of mutated sequences keyed by OID.

    Returns:
    - list[list[int]]: A list of encoded sequences, where each sequence is a list of integers.
    """
    if not isinstance(mutated_sequences, dict):
        raise TypeError(f"mutated_sequences is {type(mutated_sequences)}, but expected dict[str, str]")

    amino_acid_to_int = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY", start=1)}
    encoded_sequences = []

    for seq in mutated_sequences.values():
        encoded_seq = [amino_acid_to_int.get(aa, 0) for aa in seq]  # 0 for unknown AAs
        encoded_sequences.append(encoded_seq)

    return encoded_sequences

# %%
def generate_mutated_sequences(df: pd.DataFrame, 
                               wildtype_sequences: dict[str, dict[str, str]]|pd.DataFrame, 
                               similarity_score: Optional[float] = None
                               ) -> dict[str, dict[str, any]]:
    """
    Generate mutated sequences and return them along with labels and weights.

    Parameters:
    - df (pd.DataFrame): The input data containing mutation details.
    - wildtype_sequences (dict[str, dict[str, str]]): A dictionary of wild type sequences, 
      where the first key is the species, and the nested dictionary contains sequence types.
    - similarity_score (float, optional): The similarity score to use for non-human species. Default is None.

    Returns:
    - dict: A dictionary containing:
        - 'mutated_sequences': dict[str, str], a dictionary of mutated sequences keyed by OID.
        - 'labels': dict[str, int], a dictionary of labels keyed by OID, representing mutation effects.
        - 'weights': list[float], a list of weights corresponding to each sequence based on species similarity.
    """
    
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")
    if not isinstance(wildtype_sequences, typing.Mapping|pd.DataFrame):
        raise TypeError(f"wildtype_sequences is {type(wildtype_sequences)}, but expected dict[str, dict[str, str]]")
    if similarity_score is not None and not isinstance(similarity_score, (int, float)):
        raise TypeError(f"similarity_score is {type(similarity_score)}, but expected int or float or None")

    def get_label(effect: str) -> int:
        """ Determine the label based on the mutation's effect. """
        if effect == 'loss-of-function':
            return 0
        elif effect == 'no-net-effect':
            return 1
        else:
            return 2

    mutated_sequences = {}
    labels = {}
    weights = []

    for oid, group in df.groupby('OID'):
        if group['Modification type'].iloc[0] == 'frameshift':
            continue  # Skip frameshift mutations

        species = group['Species'].iloc[0]

        if species not in wildtype_sequences:
            raise ValueError(f"Unknown species '{species}' in OID '{oid}'. Check the input data.")

        sequence = wildtype_sequences[species]['alpha']
        if similarity_score:
            weights.append(1 if species == 'human' else similarity_score)

        # Apply all mutations in the current group
        for _, row in group.iterrows():
            try:
                sequence = apply_mutation(row, sequence)
            except Exception as e:
                raise ValueError(f"Error applying mutation for OID '{oid}': {e}")

        mutated_sequences[oid] = sequence
        labels[oid] = get_label(group['Effect'].iloc[0])
    
    result = {'mutated_sequences': mutated_sequences, 'labels': labels, 'weights': weights}
    return result

# %%
def get_global_similarity_score(seq1: str,
                                seq2: str,
                                matrix: dict
                                ) -> float:
    """
    Computes the global similarity score between two sequences using a substitution matrix.

    Parameters:
    - seq1 (str): The first sequence to align.
    - seq2 (str): The second sequence to align.
    - matrix (dict): A substitution matrix for scoring (e.g., Bio.SubsMat.MatrixInfo.blosum62).

    Returns:
    - float: The similarity score as a ratio of the best alignment score to the maximum possible alignment score.
    """
    if not isinstance(seq1, str):
        raise TypeError(f"seq1 is {type(seq1)}, but expected str")
    if not isinstance(seq2, str):
        raise TypeError(f"seq2 is {type(seq2)}, but expected str")
    if not isinstance(matrix, dict):
        raise TypeError(f"matrix is {type(matrix)}, but expected dict")
    if len(seq1) == 0 or len(seq2) == 0:
        raise ValueError("Sequences must not be empty.")
    
    try:
        alignments = pairwise2.align.globaldx(seq1, seq2, matrix)
        max_alignments = pairwise2.align.globaldx(seq1, seq1, matrix)
    except Exception as e:
        raise ValueError(f"Error during sequence alignment: {e}")
    
    if not alignments or not max_alignments:
        raise ValueError("No valid alignments found. Check the sequences and matrix.")

    # Extract the best alignment (assuming the first one is the best)
    best_alignment_score = alignments[0].score
    max_alignment_score = max_alignments[0].score
    
    # Calculate similarity score as the ratio of the alignment score to the maximum possible score
    similarity_score = best_alignment_score / max_alignment_score
    return similarity_score

# %%
def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads mutation data from a CSV file, replaces infinite values with NaN, and splits
    amino acid position ranges into individual rows.

    Parameters:
    - file_path (str): Path to the CSV file containing mutation data.

    Returns:
    - pd.DataFrame: A preprocessed DataFrame with split amino acid positions.
    """
    if not isinstance(file_path, str):
        raise TypeError(f"file_path is {type(file_path)}, but expected str")
    
    try:
        data = pd.read_csv(file_path, delimiter=';')
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except pd.errors.ParserError:
        raise ValueError(f"Error parsing the file: {file_path}")
    
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    split_data = split_aa_position(data)
    
    return split_data

# %%
def one_hot_encode_columns(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encodes specified columns of a DataFrame.

    Parameters:
    - df (pd.DataFrame): The input DataFrame containing categorical data.
    - columns (list[str]): A list of column names to one-hot encode.

    Returns:
    - tuple[pd.DataFrame, list[str]]: A tuple containing:
        - The DataFrame with one-hot encoded columns joined to the original data.
        - The headers of the newly created columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")
    if not isinstance(columns, list):
        raise TypeError(f"columns is {type(columns)}, but expected list")
    if not all(isinstance(column, str) for column in columns):
        raise TypeError(f"All column names must be strings.")
    
    # One-hot encode the specified columns
    one_hot = pd.get_dummies(df[columns], prefix=columns, dtype=float)
    
    # Join the one-hot encoded columns back to the DataFrame and drop the original columns
    encoded_df = df.drop(columns, axis=1).join(one_hot)
    encoded_df.reset_index(drop=True, inplace=True)
    
    # Get the headers of the newly created columns
    new_columns = list(one_hot.columns)
    
    return encoded_df, new_columns

# %%
def split_aa_position(df: pd.DataFrame) -> pd.DataFrame:
    """
    Splits rows with a range of amino acid positions into individual rows for each position.
    
    Parameters:
    - df (pd.DataFrame): A DataFrame containing the mutation data with an 'AA position' column.

    Returns:
    - pd.DataFrame: A DataFrame with expanded rows for each amino acid position.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")
    
    new_rows = []
    
    for index, row in df.iterrows():
        aa_position = row['AA position']
        
        if isinstance(aa_position, str) and ' - ' in aa_position:
            start, end = map(int, aa_position.split(' - '))
            for position in range(start, end + 1):
                new_row = row.copy()
                new_row['AA position'] = position
                new_rows.append(new_row)
        else:
            try:
                row['AA position'] = int(aa_position)
            except ValueError:
                raise ValueError(f"Unable to convert 'AA position' to int: {aa_position}")
            new_rows.append(row)

    return pd.DataFrame(new_rows).reset_index(drop=True)


