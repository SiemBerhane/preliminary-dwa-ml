from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd
from scipy.signal.windows import gaussian
from sklearn import preprocessing
import torch

import run_model
import tensorflow as tf
import models
from helper_functions import training_testing


SCALERS = {
    "minmax": preprocessing.MinMaxScaler,
    "standard": preprocessing.StandardScaler,
}


@dataclass(frozen=True)
class OptunaSearchConfig:
    n_trials: int = 3
    max_records: int | None = 32
    validation_fraction: float = 0.25
    random_seed: int = 42
    window_sizes: tuple[int, ...] = (3, 5, 7)
    scaler_names: tuple[str, ...] = ("minmax", "standard")
    gaussian_std_range: tuple[float, float] = (1.0, 10.0)
    kfolds: int = 5
    batch_size: int = 4
    epochs: int = 10
    patience: int = 100
    learning_rate: float = 0.001
    positive_weight: float = 200.0
    include_lengths: bool = True
    ampl_proc: str = "bg_sub"

    # Validation of configuration values, called automatically after initialization
    def __post_init__(self):
        if self.n_trials < 1:
            raise ValueError("n_trials must be positive.")
        if self.max_records is not None and self.max_records < 2:
            raise ValueError("max_records must allow a train/validation split.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if not self.window_sizes or any(
            size < 1 or size % 2 == 0 for size in self.window_sizes
        ):
            raise ValueError("window_sizes must contain positive odd integers.")
        
        low, high = self.gaussian_std_range
        if low <= 0 or high < low:
            raise ValueError(
                "gaussian_std_range must contain positive ordered bounds."
            )
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 0:
            raise ValueError(
                "batch_size and epochs must be positive; patience nonnegative."
            )
        if not self.scaler_names:
            raise ValueError("At least one scaler must be configured.")
        
        unknown_scalers = set(self.scaler_names) - SCALERS.keys()
        if unknown_scalers:
            raise ValueError(f"Unknown scalers: {sorted(unknown_scalers)}")


def _window_values(trial, config):
    window_type = trial.suggest_categorical(
        "window_type", ("gaussian", "binary")
    )
    window_size = trial.suggest_categorical(
        "window_size", config.window_sizes
    )

    if window_type == "gaussian":
        low, high = config.gaussian_std_range
        window_std = trial.suggest_float("window_std", low, high)
        values = gaussian(window_size, std=window_std)
    else:
        values = np.ones(window_size, dtype=np.float32)

    return values


def _scale_splits(train, validation, trial, config):
    columns = [("freq", "freq"), ("ampl", "baseline_subtracted_ampl")]
    if config.include_lengths:
        columns.append(("length", "length"))

    for output_name, source_column in columns:
        scaler_name = trial.suggest_categorical(
            f"{output_name}_scaler", config.scaler_names
        )
        scaler = SCALERS[scaler_name]()
        train[f"scaled_{output_name}"], validation[f"scaled_{output_name}"] = (
            run_model.scale_data(
                train[source_column], validation[source_column], scaler
            )
        )


def _make_loader(data, max_len, config, shuffle):
    return run_model.prepare_torch_datasets(
        data,
        max_len,
        is_sig2sig=True,
        include_lengths=config.include_lengths,
        ampl_proc=config.ampl_proc,
        is_freq_scaled=True,
        is_ampl_scaled=True,
        is_length_scaled=config.include_lengths,
        shuffle=shuffle,
        batch_size=config.batch_size,
    )

def _compute_f1_score(precision, recall):
    """Compute the F1 score given precision and recall values."""
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def make_objective(data, config=OptunaSearchConfig()):
    """Create an Optuna objective that minimizes validation peak-bin error."""
    data = data.copy() # if max_records is not set, take entire dataset; otherwise, take first max_records rows
    if config.max_records is not None:
        data = data.iloc[:config.max_records].copy()
    max_len = int(data["freq"].map(len).max())

    def objective(trial):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(config.random_seed)
        torch.manual_seed(config.random_seed)

        trial_data = data.copy()
        window_values = _window_values(trial, config)
        trial_data["res_freq_map"] = run_model.add_res_freq_map(
            trial_data, window_values=window_values
        )

        train, validation = run_model.split_data(
            trial_data,
            test_frac=config.validation_fraction,
            random_state=config.random_seed,
        )
        train = train.copy()
        validation = validation.copy()
        _scale_splits(train, validation, trial, config)

        train_loader, win_size, channel = _make_loader(
            train, max_len, config, shuffle=True
        )
        validation_loader, _, _ = _make_loader(
            validation, max_len, config, shuffle=False
        )
        model = models.sig2sig_unet(win_size, channel)

        with TemporaryDirectory(prefix="dwa-optuna-") as temp_dir:
            model_path = Path(temp_dir) / "model.keras"
            history, training_time = training_testing.train_keras_model(
                model=model,
                data_loader=train_loader,
                epochs=config.epochs,
                save_model_path=str(model_path),
                optim=tf.keras.optimizers.Adam(
                    learning_rate=config.learning_rate
                ),
                loss=tf.keras.losses.BinaryCrossentropy(),
                batch_size=config.batch_size,
                patience=config.patience,
                positive_weight=config.positive_weight,
            )
            metrics = training_testing.test_keras_model(
                str(model_path), validation_loader, batch_size=config.batch_size
            )


        train_f1_score = _compute_f1_score(
            history["peak_precision"][-1], history["peak_recall"][-1]
        )
        trial.set_user_attr("training_f1_score", float(train_f1_score))

        trial.set_user_attr("training_time", float(training_time))
        trial.set_user_attr(
            "training_bin_error", float(history["peak_bin_error"][-1])
        )
        trial.set_user_attr(
            "training_peak_precision", float(history["peak_precision"][-1])
        )
        trial.set_user_attr(
            "training_peak_recall", float(history["peak_recall"][-1])
        )

        for name, value in metrics.items():
            trial.set_user_attr(
                f"validation_{name}",
                None if value is None else float(value),
            )

        val_f1_score = _compute_f1_score(
            metrics["peak_precision"], metrics["peak_recall"]
        )
        trial.set_user_attr("validation_f1_score", float(val_f1_score))

        return float(metrics["peak_bin_error"])

    return objective


def run_optuna_search(data, config=OptunaSearchConfig()):
    """Run a seeded Optuna study and return the completed study."""
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.random_seed),
    )
    study.optimize(
        make_objective(data, config),
        n_trials=config.n_trials,
        gc_after_trial=True,
    )
    return study
