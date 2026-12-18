import logging
from functools import partial

from src.config.study_config import StudyConfig
from src.domain.entities import UnlearningMethod
from src.modeling.network_classifier import NetworkClassifier
from src.modeling.network_store import NetworkStore
from src.modeling.network_trainer import NetworkTrainer
from src.modeling.unlearner_factory import UnlearnerFactory
from src.modeling.unlearning_entities import UnlearningContext, UnlearningOutcome

logger = logging.getLogger(__name__)


@UnlearnerFactory.register(UnlearningMethod.RETRAIN)
class RetrainUnlearner:
    """
    Interface for exact unlearning by retraining the classifier from scratch
    on the retain set with the original schedule, which defines the model
    that every other method should be indistinguishable from.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        _seed(context: UnlearningContext) -> int:
            Returns the initialisation and ordering seed of the retraining.

        _checkpoint_name(context: UnlearningContext) -> str:
            Returns the checkpoint name of the retrained network.

        unlearn(context: UnlearningContext) -> UnlearningOutcome:
            Returns the retrained classifier and the number of optimisation steps it required.
    """


    def __init__(self, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> None:
        self.config: StudyConfig = config
        self.trainer: NetworkTrainer = trainer
        self.store: NetworkStore = store

    def _seed(self, context: UnlearningContext) -> int:
        return context.partition.seed

    def _checkpoint_name(self, context: UnlearningContext) -> str:
        return f"{context.name_prefix}_retrain"

    def unlearn(self, context: UnlearningContext) -> UnlearningOutcome:
        training = self.config.training
        seed = self._seed(context)
        optimise = partial(
            self.trainer.descend,
            inputs=context.inputs[context.retain_indices],
            labels=context.labels[context.retain_indices],
            learning_rate=training.learning_rate,
            max_epochs=training.epochs,
            seed=seed,
        )
        network, steps = self.store.obtain(self._checkpoint_name(context), seed, optimise)
        logger.info(f"Retraining request successfully served. Model: {self._checkpoint_name(context)}. Steps: {steps}.")
        return UnlearningOutcome(classifier=NetworkClassifier(network, self.trainer), steps=steps)
