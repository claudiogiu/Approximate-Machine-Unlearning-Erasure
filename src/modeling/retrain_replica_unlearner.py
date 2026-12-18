from src.domain.entities import UnlearningMethod
from src.modeling.retrain_unlearner import RetrainUnlearner
from src.modeling.unlearner_factory import UnlearnerFactory
from src.modeling.unlearning_entities import UnlearningContext


@UnlearnerFactory.register(UnlearningMethod.RETRAIN_REPLICA)
class RetrainReplicaUnlearner(RetrainUnlearner):
    """
    Interface for a second exact retraining on the same retain set with an
    independent initialisation and sample ordering, whose distance from the
    reference retraining measures how far two models that never saw the
    forgotten data differ by chance alone, so that the deviations of the
    approximate methods are judged against that natural variability.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        _seed(context: UnlearningContext) -> int:
            Returns the run seed shifted by the declared replica offset.

        _checkpoint_name(context: UnlearningContext) -> str:
            Returns the checkpoint name of the replica network.

        unlearn(context: UnlearningContext) -> UnlearningOutcome:
            Returns the retrained classifier and the number of optimisation steps it required.
    """


    def _seed(self, context: UnlearningContext) -> int:
        return context.partition.seed + self.config.replica_seed_offset

    def _checkpoint_name(self, context: UnlearningContext) -> str:
        return f"{context.name_prefix}_retrain_replica"
