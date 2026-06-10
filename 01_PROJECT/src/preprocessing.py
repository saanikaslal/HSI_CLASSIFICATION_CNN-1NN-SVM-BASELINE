import scipy.io as sio
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_hsi_dataset(
    data_path,
    gt_path,
    data_key,
    gt_key
):
    """
    Load HSI dataset and ground truth.

    Parameters
    ----------
    data_path : str
        Path to hyperspectral cube (.mat)

    gt_path : str
        Path to ground truth (.mat)

    data_key : str
        Key inside .mat file for HSI cube

    gt_key : str
        Key inside .mat file for labels

    Returns
    -------
    X_cube : ndarray
        HSI cube (H, W, Bands)

    y_cube : ndarray
        Ground truth labels (H, W)
    """

    data = sio.loadmat(data_path)
    gt = sio.loadmat(gt_path)

    X_cube = data[data_key]
    y_cube = gt[gt_key]

    return X_cube, y_cube


def reshape_hsi_cube(X_cube, y_cube):
    """
    Convert HSI cube into ML-ready format.

    Input
    -----
    X_cube : (H, W, Bands)

    y_cube : (H, W)

    Output
    ------
    X : (pixels, bands)

    y : (pixels,)
    """

    X = X_cube.reshape(-1, X_cube.shape[2])
    y = y_cube.reshape(-1)

    return X, y


def remove_background(X, y):
    """
    Remove unlabeled pixels (label = 0).
    """

    mask = y > 0

    X_filtered = X[mask]
    y_filtered = y[mask]

    return X_filtered, y_filtered


def split_data(
    X,
    y,
    test_size=0.3,
    random_state=42
):
    """
    Stratified train-test split.
    """

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def scale_features(X_train, X_test):
    """
    Standardize spectral features.
    """

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        scaler
    )


def prepare_hsi_pipeline(
    data_path,
    gt_path,
    data_key,
    gt_key,
    test_size=0.3,
    random_state=42,
    scale=True,
    verbose=True
):
    """
    Complete preprocessing pipeline.
    """

    # Load dataset
    X_cube, y_cube = load_hsi_dataset(
        data_path,
        gt_path,
        data_key,
        gt_key
    )

    if verbose:
        print("\n===== Dataset Loaded =====")
        print("HSI Cube Shape:", X_cube.shape)
        print("Ground Truth Shape:", y_cube.shape)

    # Reshape
    X, y = reshape_hsi_cube(
        X_cube,
        y_cube
    )

    # Remove background
    X, y = remove_background(
        X,
        y
    )

    if verbose:
        print("\n===== After Background Removal =====")
        print("Feature Shape:", X.shape)
        print("Label Shape:", y.shape)
        print("Number of Classes:",
              len(np.unique(y)))

    # Train-test split
    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    if verbose:
        print("\n===== Train/Test Split =====")
        print("Train Shape:",
              X_train.shape)
        print("Test Shape:",
              X_test.shape)

    scaler = None

    # Scaling
    if scale:

        (
            X_train_scaled,
            X_test_scaled,
            scaler
        ) = scale_features(
            X_train,
            X_test
        )

    else:
        X_train_scaled = X_train
        X_test_scaled = X_test

    if verbose:
        print("\n===== Preprocessing Complete =====")

    return {

        # Processed data
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,

        'y_train': y_train,
        'y_test': y_test,

        # Raw split
        'X_train_raw': X_train,
        'X_test_raw': X_test,

        # Full processed data
        'X_processed': X,
        'y_processed': y,

        # Original cubes
        'X_cube': X_cube,
        'y_cube': y_cube,

        # Utilities
        'scaler': scaler
    }