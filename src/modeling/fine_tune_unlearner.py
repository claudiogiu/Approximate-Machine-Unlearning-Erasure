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


@UnlearnerFactory.register(UnlearningMethod.FINE_TUNE)
class FineTuneUnlearner:
    """
    Interface for approximate unlearning by continued training of the
    original model on the retain set only, relying on catastrophic forgetting
    to erode what the model memorised about the forget set.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        unlearn(context: UnlearningContext) -> UnlearningOutcome:
            Returns the fine-tuned classifier and the number of optimisation steps it required.
    """


    def __init__(self, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> None:
        self.config: StudyConfig = config
        self.trainer: NetworkTrainer = trainer
        self.store: NetworkStore = store

    def unlearn(self, context: UnlearningContext) -> UnlearningOutcome:
        unlearning = self.config.unlearning
        seed = context.partition.seed
        rule = ForgetAccuracyRule(self.trainer, context.inputs[context.forget_indices], context.labels[context.forget_indices], context.stop_accuracy)
        optimise = partial(
            self.trainer.descend,
            inputs=context.inputs[context.retain_indices],
            labels=context.labels[context.retain_indices],
            learning_rate=unlearning.fine_tune_learning_rate,
            max_epochs=unlearning.fine_tune_max_epochs,
            seed=seed,
            stop=rule,
        )
        network, steps = self.store.obtain(f"{context.name_prefix}_fine_tune", seed, optimise, context.original_state)
        logger.info(f"Fine-tuning request successfully served. Run: {context.partition.run}. Steps: {steps}.")
        return UnlearningOutcome(classifier=NetworkClassifier(network, self.trainer), steps=steps)
