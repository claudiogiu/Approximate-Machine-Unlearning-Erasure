import logging
from functools import partial

from src.config.study_config import StudyConfig
from src.domain.entities import UnlearningMethod
from src.modeling.forget_accuracy_rule import ForgetAccuracyRule
from src.modeling.network_classifier import NetworkClassifier
from src.modeling.network_store import NetworkStore
from src.modeling.network_trainer import NetworkTrainer
from src.modeling.unlearner_factory import UnlearnerFactory
from src.modeling.unlearning_entities import UnlearningContext, UnlearningOutcome

logger = logging.getLogger(__name__)


@UnlearnerFactory.register(UnlearningMethod.GRADIENT_ASCENT)
class GradientAscentUnlearner:
    """
    Interface for approximate unlearning by gradient ascent on the
    cross-entropy of the forget set only, which pushes the original model
    away from the forgotten samples without looking at the retained ones.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        unlearn(context: UnlearningContext) -> UnlearningOutcome:
            Returns the classifier after the ascent and the number of optimisation steps it required.
    """


    def __init__(self, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> None:
        self.config: StudyConfig = config
        self.trainer: NetworkTrainer = trainer
        self.store: NetworkStore = store

    def unlearn(self, context: UnlearningContext) -> UnlearningOutcome:
        unlearning = self.config.unlearning
        seed = context.partition.seed
        forget_inputs, forget_labels = context.inputs[context.forget_indices], context.labels[context.forget_indices]
        optimise = partial(
            self.trainer.ascend,
            inputs=forget_inputs,
            labels=forget_labels,
            learning_rate=unlearning.gradient_ascent_learning_rate,
            max_epochs=unlearning.gradient_ascent_max_epochs,
            seed=seed,
            stop=ForgetAccuracyRule(self.trainer, forget_inputs, forget_labels, context.stop_accuracy),
        )
        network, steps = self.store.obtain(f"{context.name_prefix}_gradient_ascent", seed, optimise, context.original_state)
        logger.info(f"Gradient ascent request successfully served. Run: {context.partition.run}. Steps: {steps}.")
        return UnlearningOutcome(classifier=NetworkClassifier(network, self.trainer), steps=steps)
