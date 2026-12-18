from enum import Enum


class UnlearningMethod(str, Enum):
    """Enumeration defining the models compared by the study: the exact retraining with its independent replica, and the approximate methods."""

    RETRAIN = "RETRAIN"
    RETRAIN_REPLICA = "RETRAIN_REPLICA"
    FINE_TUNE = "FINE_TUNE"
    GRADIENT_ASCENT = "GRADIENT_ASCENT"
    RANDOM_LABEL = "RANDOM_LABEL"


class MetricField(str, Enum):
    """Enumeration defining the fields of the metrics recorded for every model and run."""

    RUN = "run"
    METHOD = "method"
    FORGET_ACCURACY = "forget_accuracy"
    TEST_ACCURACY = "test_accuracy"
    MIA_EFFICACY = "mia_efficacy"
    RELATIVE_STEPS = "relative_steps"
