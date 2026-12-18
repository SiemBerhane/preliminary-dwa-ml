from dataclasses import dataclass
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd
from scipy.signal.windows import gaussian
from sklearn import preprocessing
from sklearn import metrics 
import torch

import run_model
import tensorflow as tf
import models
from helper_functions import training_testing


SCALERS = {
    "minmax": preprocessing.MinMaxScaler,
    "standard": preprocessing.StandardScaler,
}

OPTIMIZERS = {
    "adam": tf.keras.optimizers.Adam,
    "adamw": tf.keras.optimizers.AdamW,
    "rmsprop": tf.keras.optimizers.RMSprop,
    "sgd": tf.keras.optimizers.SGD,
}

LOSSES = {
    "binary_crossentropy": models.MaskedWeightedBinaryCrossentropy,
    "mean_squared_error": tf.keras.losses.MeanSquaredError,
}
WINDOW_TYPES = ("gaussian", "binary")


@dataclass(frozen=True)
class OptunaSearchConfig:
    """
    Configuration for Optuna hyperparameter search. This class holds all the parameters that can be tuned during the search process.

    Args:
        n_trials (int): Number of trials for the Optuna search.
        max_records (int | None): Maximum number of records to use for the search. If None, all records are used.
        validation_fraction (float): Fraction of data to use for validation.
        random_seed (int): Random seed for reproducibility.
        window_sizes (tuple[int, ...]): Tuple of window sizes to consider. For single window size, use a tuple with one element e.g. (5,).
        window_types (tuple[str, ...]): Tuple of window types to consider. Must be a subset of WINDOW_TYPES=("binary", "gaussian").
        scaler_names (tuple[str, ...]): Tuple of scaler names to consider. Must be a subset of SCALERS=("minmax", "standard").
        gaussian_std_range (tuple[float, float]): Range of standard deviations for Gaussian windows.
        batch_size (int): Batch size for training.
        epochs (int): Number of epochs for training.
        patience (int): Number of epochs with no improvement after which training will be stopped.
        learning_rate (float | None): Fixed learning rate. If None, learning rate will be tuned within learning_rate_range.
        learning_rate_range (tuple[float, float]): Range of learning rates to consider if learning_rate is None.
        optimizer_names (tuple[str, ...]): Tuple of optimizer names to consider. Must be a subset of OPTIMIZERS=("adam", "adamw", "rmsprop", "sgd").
        loss_names (tuple[str, ...]): Tuple of loss function names to consider. Must be a subset of LOSSES=("binary_crossentropy", "mean_squared_error").
        positive_weight (float): Weight for positive samples in the loss function.
        positive_weight_range (tuple[float, float] | None): Optional log-scaled range for tuning the positive weight. If set to None, fixed positive_weight is used instead.
        best_model_path (str | None): Optional path for saving the best trial's Keras model.
        include_lengths (bool): Whether to include lengths in the model input.
        ampl_proc (str): Method for processing amplitude data. Options are ("raw", "bg_sub", "smooth"). "bg_sub" reproduces plots seen in the DWA DAQ 
    """
    
    n_trials: int = 3
    max_records: int | None = 32
    validation_fraction: float = 0.25
    random_seed: int = 42
    window_sizes: tuple[int, ...] = (3, 5, 7)
    window_types: tuple[str, ...] = WINDOW_TYPES
    scaler_names: tuple[str, ...] = ("minmax", "standard")
    gaussian_std_range: tuple[float, float] = (1.0, 10.0)
    batch_size: int = 4
    epochs: int = 100
    patience: int = 6
    learning_rate: float | None = None
    learning_rate_range: tuple[float, float] = (1e-5, 1e-2)
    optimizer_names: tuple[str, ...] = ("adam", "rmsprop", "sgd")
    loss_names: tuple[str, ...] = (
        "binary_crossentropy",
        "mean_squared_error",
    )
    positive_weight: float = 200.0
    positive_weight_range: tuple[float, float] | None = None
    best_model_path: str | None = None
    include_lengths: bool = True
    ampl_proc: str = "bg_sub"

    # Validation of configuration values, called automatically after initialization
    def __post_init__(self):
        try:
            window_sizes = tuple(self.window_sizes)
        except TypeError as error:
            raise ValueError(
                "window_sizes must contain positive odd integers."
            ) from error
        if not window_sizes or any(
            not isinstance(size, (int, np.integer))
            or size < 1
            or size % 2 == 0
            for size in window_sizes
        ):
            raise ValueError("window_sizes must contain positive odd integers.")
        object.__setattr__(
            self, "window_sizes", tuple(int(size) for size in window_sizes)
        )
        if not self.window_types:
            raise ValueError("At least one window type must be configured.")
        unknown_window_types = set(self.window_types) - set(WINDOW_TYPES)
        if unknown_window_types:
            raise ValueError(
                f"Unknown window types: {sorted(unknown_window_types)}"
            )

        if self.n_trials < 1:
            raise ValueError("n_trials must be positive.")
        if self.max_records is not None and self.max_records < 2:
            raise ValueError("max_records must allow a train/validation split.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")
        
        low, high = self.gaussian_std_range
        if low <= 0 or high < low:
            raise ValueError(
                "gaussian_std_range must contain positive ordered bounds."
            )
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 0:
            raise ValueError(
                "batch_size and epochs must be positive; patience nonnegative."
            )
        learning_rate_low, learning_rate_high = self.learning_rate_range
        if learning_rate_low <= 0 or learning_rate_high < learning_rate_low:
            raise ValueError(
                "learning_rate_range must contain positive ordered bounds."
            )
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive when specified.")
        if self.positive_weight <= 0:
            raise ValueError("positive_weight must be positive.")
        if self.positive_weight_range is not None:
            positive_weight_low, positive_weight_high = (
                self.positive_weight_range
            )
            if (
                positive_weight_low <= 0
                or positive_weight_high < positive_weight_low
            ):
                raise ValueError(
                    "positive_weight_range must contain positive ordered bounds."
                )
        if not self.optimizer_names:
            raise ValueError("At least one optimizer must be configured.")
        unknown_optimizers = set(self.optimizer_names) - OPTIMIZERS.keys()
        if unknown_optimizers:
            raise ValueError(f"Unknown optimizers: {sorted(unknown_optimizers)}")
        if not self.loss_names:
            raise ValueError("At least one loss function must be configured.")
        unknown_losses = set(self.loss_names) - LOSSES.keys()
        if unknown_losses:
            raise ValueError(f"Unknown loss functions: {sorted(unknown_losses)}")
        if not self.scaler_names:
            raise ValueError("At least one scaler must be configured.")
        
        unknown_scalers = set(self.scaler_names) - SCALERS.keys()
        if unknown_scalers:
            raise ValueError(f"Unknown scalers: {sorted(unknown_scalers)}")


def _suggest_model_parameters(trial, config):
    learning_rate = config.learning_rate
    if learning_rate is None:
        learning_rate = trial.suggest_float(
            "learning_rate",
            config.learning_rate_range[0],
            config.learning_rate_range[1],
            log=True,
        )

    optimizer_name = trial.suggest_categorical(
        "optimizer", config.optimizer_names
    )
    loss_name = trial.suggest_categorical("loss_function", config.loss_names)

    if loss_name == "binary_crossentropy":
        positive_weight = config.positive_weight
        if config.positive_weight_range is not None:
            positive_weight = trial.suggest_float(
                "positive_weight",
                config.positive_weight_range[0],
                config.positive_weight_range[1],
                log=True,
            )
        loss = LOSSES[loss_name](positive_weight=positive_weight)
    else:
        loss = LOSSES[loss_name]()

    return (
        OPTIMIZERS[optimizer_name](learning_rate=learning_rate),
        loss,
    )


def _window_values(trial, config):
    window_type = trial.suggest_categorical(
        "window_type", config.window_types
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
        is_freq_scaled=True, # currently, no option to not scale ampl and freq, would need to change these lines if want to add that option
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


def _best_f1_threshold(model, data_loader, target_threshold=0.5):
    """Find the F1-maximizing prediction threshold across valid target bins. 
    Used to compute validation set metrics for more accurate evaluation of model performance."""

    true_parts = []
    score_parts = []

    for inputs, targets, sample_weights in data_loader:
        predictions = model(
            inputs.detach().cpu().numpy(), training=False
        ).numpy()
        targets = targets.detach().cpu().numpy()
        sample_weights = sample_weights.detach().cpu().numpy()

        if targets.ndim == 3:
            targets = np.squeeze(targets, axis=-1)
        if predictions.ndim == 3:
            predictions = np.squeeze(predictions, axis=-1)
        if sample_weights.ndim == 3:
            sample_weights = np.squeeze(sample_weights, axis=-1)

        if targets.shape != predictions.shape or targets.shape != sample_weights.shape:
            raise ValueError(
                "Targets, predictions, and sample weights must have matching shapes."
            )

        # stores y_true and y_pred for all valid bins
        valid = sample_weights > 0
        if np.any(valid):
            true_parts.append(
                (targets[valid] >= target_threshold).astype(np.uint8)
            )
            score_parts.append(predictions[valid])

    if not true_parts:
        raise ValueError("Training data contains no valid target bins.")

    y_true = np.concatenate(true_parts)
    y_score = np.concatenate(score_parts)
    if not np.any(y_true) or np.all(y_true):
        raise ValueError(
            "Training data must contain both positive and negative valid bins."
        )

    # used to compute the threshold that maximises F1 score, is used to calculate validation metrics
    precisions, recalls, thresholds = metrics.precision_recall_curve(y_true, y_score)
    denominator = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2 * precisions[:-1] * recalls[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_idx = np.argmax(f1_scores)
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def make_objective(data, config=OptunaSearchConfig()):
    """Create an Optuna objective that minimizes validation peak-bin error."""
    data = data.copy() # if max_records is not set, take entire dataset; otherwise, take first max_records rows
    if config.max_records is not None:
        data = data.iloc[:config.max_records].copy()
    max_len = int(data["freq"].map(len).max())

    def objective(trial):
        """
        Objective function for Optuna hyperparameter optimization.
        This function trains a model with hyperparameters suggested by the trial, evaluates it on the validation set, and returns the mean peak bin error.
        
        Optimises for the mean peak bin error on the validation set, but also stores other metrics in trial.user_attrs for analysis.
        """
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
        optimizer, loss = _suggest_model_parameters(trial, config)

        with TemporaryDirectory(prefix="dwa-optuna-") as temp_dir:
            model_path = Path(temp_dir) / "model.keras"
            history, training_time = training_testing.train_keras_model(
                model=model,
                data_loader=train_loader,
                epochs=config.epochs,
                save_model_path=str(model_path),
                optim=optimizer,
                loss=loss,
                batch_size=config.batch_size,
                patience=config.patience,
                positive_weight=config.positive_weight,
            )
            best_threshold, training_best_f1 = _best_f1_threshold(
                model, train_loader
            )
            threshold_metrics = training_testing.evaluate_peak_metrics(
                str(model_path),
                validation_loader,
                threshold=best_threshold,
            )

            trial_value = float(threshold_metrics["mean_peak_bin_error"])
            completed_trials = trial.study.get_trials(
                deepcopy=False,
                states=(optuna.trial.TrialState.COMPLETE,),
            )
            if config.best_model_path is not None and (
                not completed_trials or trial_value < trial.study.best_value
            ):
                best_model_path = Path(config.best_model_path)
                best_model_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(model_path, best_model_path)
                trial.set_user_attr(
                    "saved_best_model_path", str(best_model_path)
                )

        train_f1_score = _compute_f1_score(
            history["peak_precision"][-1], history["peak_recall"][-1]
        )
        trial.set_user_attr("training_f1_score", float(train_f1_score))
        trial.set_user_attr("training_best_f1_score", training_best_f1)
        trial.set_user_attr("best_threshold", best_threshold)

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

        for name, value in threshold_metrics.items():
            trial.set_user_attr(
                f"validation_{name}",
                None if value is None else float(value),
            )

        val_f1_score = _compute_f1_score(
            threshold_metrics["peak_precision"], threshold_metrics["peak_recall"]
        )
        trial.set_user_attr("validation_f1_score", float(val_f1_score))

        return trial_value

    return objective


def run_optuna_search(data, config=OptunaSearchConfig()):
    """Run a seeded search; the best threshold is stored in study.user_attrs."""
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.random_seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    study.optimize(
        make_objective(data, config),
        n_trials=config.n_trials,
        gc_after_trial=True,
    )
    study.set_user_attr(
        "best_threshold",
        float(study.best_trial.user_attrs["best_threshold"]),
    )
    return study
