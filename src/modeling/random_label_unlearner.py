import logging
from functools import partial

import torch

from src.config.study_config import StudyConfig
from src.domain.entities import UnlearningMethod
from src.modeling.forget_accuracy_rule import ForgetAccuracyRule
from src.modeling.network_classifier import NetworkClassifier
from src.modeling.network_store import NetworkStore
from src.modeling.network_trainer import NetworkTrainer
from src.modeling.unlearner_factory import UnlearnerFactory
from src.modeling.unlearning_entities import UnlearningContext, UnlearningOutcome

logger = logging.getLogger(__name__)


@UnlearnerFactory.register(UnlearningMethod.RANDOM_LABEL)
class RandomLabelUnlearner:
    """
    Interface for approximate unlearning by relabelling: the original model is
    trained on the retain set together with the forget samples carrying a
    random wrong class, which overwrites the memorised labels while the
    retained samples preserve the utility.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        unlearn(context: UnlearningContext) -> UnlearningOutcome:
            Returns the relabelled classifier and the number of optimisation steps it required.
    """


    def __init__(self, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> None:
        self.config: StudyConfig = config
        self.trainer: NetworkTrainer = trainer
        self.store: NetworkStore = store

    def unlearn(self, context: UnlearningContext) -> UnlearningOutcome:
        unlearning = self.config.unlearning
        classes = self.config.dataset.classes
        seed = context.partition.seed
        forget_inputs, forget_labels = context.inputs[context.forget_indices], context.labels[context.forget_indices]
        generator = torch.Generator().manual_seed(seed)
        wrong_labels = (forget_labels + torch.randint(1, classes, (len(forget_labels),), generator=generator)) % classes
        optimise = partial(
            self.trainer.descend,
            inputs=torch.cat([context.inputs[context.retain_indices], forget_inputs]),
            labels=torch.cat([context.labels[context.retain_indices], wrong_labels]),
            learning_rate=unlearning.random_label_learning_rate,
            max_epochs=unlearning.random_label_max_epochs,
            seed=seed,
            stop=ForgetAccuracyRule(self.trainer, forget_inputs, forget_labels, context.stop_accuracy),
        )
        network, steps = self.store.obtain(f"{context.name_prefix}_random_label", seed, optimise, context.original_state)
        logger.info(f"Random relabelling request successfully served. Run: {context.partition.run}. Steps: {steps}.")
        return UnlearningOutcome(classifier=NetworkClassifier(network, self.trainer), steps=steps)
