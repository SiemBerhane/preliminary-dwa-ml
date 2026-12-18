import os

from sklearn import preprocessing
# 1. Disable cuDNN autotuning BEFORE TensorFlow loads
os.environ['TF_CUDNN_USE_AUTOTUNE'] = '0'
os.environ['TF_DETERMINISTIC_OPS'] = '1'

# 2. Disable XLA compiler flags BEFORE TensorFlow loads
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
os.environ['TF_XLA_AUTO_JIT'] = '0'

from helper_functions import prepare_data, training_testing, optuna_search
from models import sig2sig_unet

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import random

from scipy.signal import windows

# import torch
import torch
import tensorflow as tf
from sklearn.model_selection import train_test_split

# code from gemini to bypass specific error
gpus = tf.config.list_physical_devices('GPU')
tf.config.optimizer.set_jit(False)

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

from torch.utils.data import DataLoader, TensorDataset


def prepare_scan_data(raw_path, proc_path, stage, dataset_name):
    """
    Prepares the dataset by merging processed and raw data, calculating resonant frequencies, and saving the final DataFrame to a pickle file.
    
    Args:
        raw_path (str): Path to the raw data.
        proc_path (str): Path to the processed data.
        stage (str): Stage of the data collection.
        dataset_name (str): Name of the dataset to be saved.
        
    Returns:
        pd.DataFrame: The final combined DataFrame with calculated resonant frequencies.
    """

    proc_scans = prepare_data.get_tension_data(proc_path, stage)
    keys_to_remove = {"scanEndMode", "measuredBy", "apaUuid", "type"}
    raw_scans = prepare_data.get_raw_data(raw_path, keys_to_remove)

    proc_df = pd.DataFrame(proc_scans)
    raw_df = pd.DataFrame(raw_scans)

    comb_df = pd.merge(raw_df, proc_df, on=["uid", "parent_folder"], how="outer")
    final_comb_df = comb_df.dropna(subset=['tension'])

    u_side_lengths = prepare_data.get_lengths("/vols/dune/sb3423/DWA/training-data/tensions/U_Layer_Tension_Template.xlsx", "U")
    v_side_lengths = prepare_data.get_lengths("/vols/dune/sb3423/DWA/training-data/tensions/V_Layer_Tension_Template.xlsx", "V")
    x_side_lengths = prepare_data.get_lengths("/vols/dune/sb3423/DWA/training-data/tensions/X_Layer_Tension_Template.xlsx", "X")
    g_side_lengths = prepare_data.get_lengths("/vols/dune/sb3423/DWA/training-data/tensions/G_Layer_Tension_Template.xlsx", "G")

    full_u_df = pd.merge(final_comb_df, u_side_lengths, on="uid", how="inner") # this only includes U layer wires
    full_v_df = pd.merge(final_comb_df, v_side_lengths, on="uid", how="inner")

    full_x_df = final_comb_df[final_comb_df["uid"].str.startswith("X", na=False)]
    full_x_df["length"] = x_side_lengths

    full_g_df = final_comb_df[final_comb_df["uid"].str.startswith("G", na=False)]
    full_g_df["length"] = g_side_lengths

    df_list = [full_u_df, full_v_df, full_x_df, full_g_df]
    final_df = pd.concat(df_list, ignore_index=True)
    
    rho = 1.52e-4
    final_df['res_freq'] = res_freq(final_df, rho)

    final_df['baseline_subtracted_ampl'] = baseline_subtract(final_df['freq'].values, final_df['ampl'].values)
    final_df['smoothed_ampl'] = smooth_data(final_df['freq'].values, final_df['baseline_subtracted_ampl'].values)

    final_df = final_df.drop(columns=["segment_id", "channel_index", "layer", "stage", "headboardNumber", "side"])
    final_df.to_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/{dataset_name}.pkl")
    
    return final_df

def res_freq(df, rho):
    """
    Calculates the resonant frequency for each wire in the DataFrame based on tension and length.
    
    Calls the calculate_res_freq function from the helper_functions.prepare_data module.
    
    Args:
        df (pd.DataFrame): DataFrame containing wire data with 'tension' and 'length' columns.
        rho (float): Linear mass density of the wire.

    Returns:
        np.ndarray: Array of resonant frequencies.
    """

    tension = df['tension'].values
    lengths = df['length'].values / 1000 # in meters
    return prepare_data.calculate_res_freq(tension, lengths, rho)

def add_res_freq_map(df, window_values=[0.2, 0.8, 1.0, 0.8, 0.2]):
    """
    Adds a resonant frequency map to the DataFrame.

    Calls the create_res_freq_map function from the helper_functions.prepare_data module

    Args:
        df (pd.DataFrame): DataFrame containing wire data.
        window_values (list): List of window values for the frequency map.

    Returns:
        pd.DataFrame: DataFrame with the added resonant frequency map.
    """
    res_freq = df['res_freq'].values
    freq = df['freq'].values
    rounded_res_freq = np.round(res_freq * 8, 0) / 8
    step = 0.125

    return prepare_data.create_res_freq_map(freq, rounded_res_freq, step, window_values)

def split_data(df, test_frac=0.2, random_state=42):
    """
    Splits the DataFrame into training and held-out sets.
    
    Args:
        df (pd.DataFrame): The input DataFrame to be split.
        test_frac (float): Fraction held out. Defaults to 0.2.
        random_state (int): Seed used to make the split reproducible.

    Returns:
        tuple [pd.DataFrame, pd.DataFrame]: A tuple containing the training and held-out DataFrames.
    """

    df_train, df_test = train_test_split(
        df, test_size=test_frac, random_state=random_state
    )
    return (df_train, df_test)

def baseline_subtract(freqs, ampls):
    """
    Performs background subtraction on the amplitude data by fitting a polynomial to the data and subtracting it.
    Calls the baseline_subtract function from the helper_functions.prepare_data module.
     Args:
        freq (list): 2D list of all frequency data for each scan.
        ampl (list): 2d list of all amplitude data for each scan.
    Returns:
        list: 2D list of smoothed amplitude data for each scan.
    """
    smoothed_ampls = [prepare_data.baseline_subtracted(freq, np.cumsum(ampl)) for freq, ampl in zip(freqs, ampls)]
    return smoothed_ampls

def smooth_data(freqs, ampls):
    """
    Smooths the amplitude data using a Savitzky-Golay filter.
    Calls the smooth_data function from the helper_functions.prepare_data module.
    Args:
        freq (list): 2D list of all frequency data for each scan.
        ampl (list): 2d list of all amplitude data for each scan.
    Returns:
        list: 2D list of smoothed amplitude data for each scan.
    """
    smoothed_ampls = [prepare_data.smooth_data(freq, ampl) for freq, ampl in zip(freqs, ampls)]
    return smoothed_ampls

def scale_data(train, test, scaler):
    """
    Scales data using the provided scaler. The scaler is fitted on the training data 
    and then applied to both training and testing data. Inputs should be dataframe columns.

    Args:
        train (pd.Series): Series containing the training data.
        test (pd.Series): Series containing the testing data.
        scaler (sklearn.preprocessing): Sklearn scaler object (e.g., StandardScaler, MinMaxScaler) to scale the data.
        None: If no scaling is desired.

    Returns:
        train (pd.Series): Scaled training Series.
        test (pd.Series): Scaled testing Series.
    """

    if scaler is None:
        return (train, test)

    train_values = train.to_numpy()
    test_values = test.to_numpy()

    # Scalar columns (for example, wire length) need a 2-D matrix, while
    # amplitude/frequency columns contain variable-length arrays.
    first_train_value = np.asarray(train_values[0])
    if first_train_value.ndim == 0: # if scalar, first element will be a 0-D array, otherwise it will be a 1-D array
        train_flat = train_values.reshape(-1, 1)
        scaler.fit(train_flat)

        train = pd.Series(
            scaler.transform(train_values.reshape(-1, 1)).flatten(),
            index=train.index,
            name=train.name,
        )
        test = pd.Series(
            scaler.transform(test_values.reshape(-1, 1)).flatten(),
            index=test.index,
            name=test.name,
        )
        return (train, test)

    flat_train = np.concatenate(
        [np.asarray(value).reshape(-1) for value in train_values]
    ).reshape(-1, 1)
    scaler.fit(flat_train)

    train = train.apply(
        lambda x: scaler.transform(np.asarray(x).reshape(-1, 1)).flatten().tolist()
    )
    test = test.apply(
        lambda x: scaler.transform(np.asarray(x).reshape(-1, 1)).flatten().tolist()
    )

    return (train, test)

def normalise_lengths(lengths):
    """"
    Normalises the lengths to the range [0, 1] by dividing by the maximum length.

    Args:
        lengths (np.ndarray): Array of lengths to be normalised.

    Returns:
        np.ndarray: Array of normalised lengths in the range [0, 1].
    """
    return lengths / np.max(lengths)

def prepare_torch_datasets(
    df,
    max_len,
    is_sig2sig=True,
    include_lengths=False,
    ampl_proc="raw",
    is_freq_scaled=False,
    is_ampl_scaled=False,
    is_length_scaled=False,
    shuffle=True,
    batch_size=32,
):
    """
    Prepares PyTorch datasets and dataloaders from a pandas DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame.
        max_len (int): The maximum length of the input data.
        include_lengths (bool): Whether to include lengths in the dataset.
        is_sig2sig (bool): Whether to create a signal-to-signal dataset.
        ampl_proc (str): Type of amplitude data to use ("raw", "bg_sub", "smooth" ).
        is_freq_scaled (bool): Whether the frequency data is scaled.
        is_ampl_scaled (bool): Whether the amplitude data is scaled.
        shuffle (bool): Whether to shuffle batches during training.
        batch_size (int): Number of samples per batch.

    Returns:
        dloader (torch.utils.data.DataLoader): PyTorch DataLoader.
        win_size (int): The window size of the input data.
        channel (int): The number of channels in the input data.
    """
    X_padded, y_tensor, sample_weights = prepare_data.create_torch_datasets(
        df,
        max_len,
        sig2sig=is_sig2sig,
        include_lengths=include_lengths,
        ampl_proc=ampl_proc,
        is_freq_scaled=is_freq_scaled,
        is_ampl_scaled=is_ampl_scaled,
        is_length_scaled=is_length_scaled
    )
    dataset = TensorDataset(X_padded, y_tensor, sample_weights)
    dloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return (dloader, X_padded.shape[1], X_padded.shape[2])

def train_model(model, dloader_train, epochs, save_model_path, optim, loss, batch_size, patience):
    
    history, training_time = training_testing.train_keras_model(model, dloader_train, epochs, save_model_path, optim, loss, batch_size, patience)
    return (history, training_time)

def test_model(model_path, dloader_test, batch_size):
    return training_testing.test_keras_model(model_path, dloader_test, batch_size)

def plot_history(key, history, save_path):
    fig, ax = plt.subplots()

    try:
        ax.plot(history[key], label=f'Training {key}')
    except KeyError:
        print(f"Key '{key}' not found in history. Available keys: {list(history.keys())}")
        return
    
    ax.grid(True)
    ax.set_title(f'Training {key} over Epochs')
    ax.set_xlabel("Epochs")
    ax.set_ylabel(key)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    if len(tf.config.list_physical_devices("GPU")) == 0:
        print("No GPU found...")
        exit(1)
    else:
        print(f"GPU with name <{tf.test.gpu_device_name()}> found. Proceeding with training...")
        # print(torch.cuda.get_device_name(0))
        
    raw_path = "/vols/dune/amh24/APA-DWA-measurements/4ml/scanData/raw/APA_APA30_PostCold_27_01_26/"
    proc_path = "/vols/dune/amh24/APA-DWA-measurements/4ml/scanData/processed/APA30_PostCold_27_01_26.json"
    stage = "DWA Development"
    dataset_name = "APA30_PostCold_27_01_26"

    # each gpu has a different venv since they have different CUDA versions
    # tesla requires older versions of tf and therefore older versions of pandas, numpy, etc which causes issues when reading pickle files created with newer versions of these libraries
    gpu = "tesla" # either tesla or blackwell 

    if gpu == "blackwell":
        if os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/{dataset_name}.pkl"):
            print(f"Loading dataset from datasets/{dataset_name}.pkl")
            df = pd.read_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/{dataset_name}.pkl")
        else:
            print(f"Preparing dataset and saving to datasets/{dataset_name}.pkl")
            df = prepare_scan_data(raw_path, proc_path, stage, dataset_name)
    elif gpu == "tesla":
        if os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/{dataset_name}.parquet"):
            print(f"Loading dataset from datasets/{dataset_name}.parquet")
            df = pd.read_parquet(f"/vols/dune/sb3423/DWA/pickle_datasets/{dataset_name}.parquet")
        else:
            print(f"Preparing dataset and saving to datasets/{dataset_name}.parquet")
            df = prepare_scan_data(raw_path, proc_path, stage, dataset_name)
    else:
        raise Exception("Invalid GPU specified. Please choose either 'blackwell' or 'tesla'.")
        exit(1)
    
    # data centric testing
    # 0.6 train, 0.2 val, 0.2 test as optuna performs [0.8,0.2] split for train-val
    if gpu == "blackwell":
        if os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.pkl") and os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.pkl"):
            print(f"Loading training and test datasets from datasets/training_df/{dataset_name}_train.pkl and datasets/test_df/{dataset_name}_test.pkl")
            df_train = pd.read_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.pkl")
            df_test = pd.read_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.pkl")
        else:
            print(f"Splitting dataset into training and test datasets and saving to datasets/training_df/{dataset_name}_train.pkl and datasets/test_df/{dataset_name}_test.pkl")
            df_train, df_test = split_data(df, test_frac=0.2, random_state=42)
            df_train.to_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.pkl")
            df_test.to_pickle(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.pkl")

    elif gpu == "tesla":
        if os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.parquet") and os.path.exists(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.parquet"):
            print(f"Loading training and test datasets from datasets/training_df/{dataset_name}_train.parquet and datasets/test_df/{dataset_name}_test.parquet")
            df_train = pd.read_parquet(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.parquet")
            df_test = pd.read_parquet(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.parquet")
        else:
            print(f"Splitting dataset into training and test datasets and saving to datasets/training_df/{dataset_name}_train.parquet and datasets/test_df/{dataset_name}_test.parquet")
            df_train, df_test = split_data(df, test_frac=0.2, random_state=42)
            df_train.to_parquet(f"/vols/dune/sb3423/DWA/pickle_datasets/training_df/{dataset_name}_train.parquet", index=False)
            df_test.to_parquet(f"/vols/dune/sb3423/DWA/pickle_datasets/test_df/{dataset_name}_test.parquet", index=False)
    else:
        raise Exception("Invalid GPU specified. Please choose either 'blackwell' or 'tesla'.")
        exit(1)

    model_or_data = "model_params" # either "model_params" or "data_params"
    search_config = optuna_search.OptunaSearchConfig(
        n_trials = 50,
        max_records = None,
        validation_fraction = 0.2,
        random_seed = 42,
        window_sizes= (np.arange(3, 25, 2)),
        gaussian_std_range=(1, 30),
        window_types = ("binary", "gaussian"),
        scaler_names = ("minmax", "standard"),
        batch_size = 32,
        epochs = 100,
        patience = 5,
        learning_rate = 1e-3,
        learning_rate_range = (1e-5, 1e-2), # only used if learning_rate is None
        optimizer_names = ("adam",),
        loss_names = (
            "binary_crossentropy",
        ),
        positive_weight = 200.0,
        positive_weight_range = (20.0, 2000.0),
        best_model_path = f"/vols/dune/sb3423/DWA/unet-models/{dataset_name}_{model_or_data}_best.keras",
        include_lengths = True,
        ampl_proc = "bg_sub", 
    )

    study = optuna_search.run_optuna_search(df_train, search_config)
    file_text = f"Best validation bin error: {study.best_value:.2f}"
    file_text += f"\nBest preprocessing pipeline: {study.best_params}"
    file_text += f"\nBest trial: {study.best_trial}"

    trials_df = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state", "duration")
    )
    sorted_trials_df = trials_df.sort_values(by="value", ascending=False)
    with open(f"UNet/optuna_search_results/{model_or_data}/text_files/{dataset_name}_optuna_search_results.txt", "w") as f:
        f.write(file_text)
        f.write("\n\n")

    with open(f"UNet/optuna_search_results/{model_or_data}/dataframes/{dataset_name}_optuna_search_results.txt", "w") as f:
        f.write(sorted_trials_df.to_string())

