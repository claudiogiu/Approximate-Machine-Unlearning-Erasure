from typing import Any, Tuple, Type

from src.modeling.fine_tune_unlearner import FineTuneUnlearner
from src.modeling.gradient_ascent_unlearner import GradientAscentUnlearner
from src.modeling.random_label_unlearner import RandomLabelUnlearner
from src.modeling.retrain_replica_unlearner import RetrainReplicaUnlearner
from src.modeling.retrain_unlearner import RetrainUnlearner

REGISTERED_UNLEARNERS: Tuple[Type[Any], ...] = (RetrainUnlearner, RetrainReplicaUnlearner, FineTuneUnlearner, GradientAscentUnlearner, RandomLabelUnlearner)
