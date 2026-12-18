import logging
from typing import Callable, ClassVar, Dict, Type

from src.config.study_config import StudyConfig
from src.domain.entities import UnlearningMethod
from src.domain.ports import Unlearner
from src.modeling.network_store import NetworkStore
from src.modeling.network_trainer import NetworkTrainer
from src.modeling.unlearning_entities import UnlearningContext, UnlearningOutcome

logger = logging.getLogger(__name__)


class UnlearnerFactory:
    """
    Interface for registering and instantiating the unlearning methods, so
    that the compared methods are chosen by configuration and a new method is
    added as a new registered class without touching its callers.

    Attributes:
        _registry (Dict[UnlearningMethod, Type[Unlearner[UnlearningContext, UnlearningOutcome]]]): Mapping between methods and their implementations.

    Methods:
        register(method: UnlearningMethod) -> Callable[[Type[Unlearner[UnlearningContext, UnlearningOutcome]]], Type[Unlearner[UnlearningContext, UnlearningOutcome]]]:
            Returns a class decorator that binds the decorated implementation to the supplied method.

        create(method: UnlearningMethod, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> Unlearner[UnlearningContext, UnlearningOutcome]:
            Instantiates the implementation registered for the supplied method.
    """

    _registry: ClassVar[Dict[UnlearningMethod, Type[Unlearner[UnlearningContext, UnlearningOutcome]]]] = {}

    @classmethod
    def register(cls, method: UnlearningMethod) -> Callable[[Type[Unlearner[UnlearningContext, UnlearningOutcome]]], Type[Unlearner[UnlearningContext, UnlearningOutcome]]]:
        def decorator(implementation: Type[Unlearner[UnlearningContext, UnlearningOutcome]]) -> Type[Unlearner[UnlearningContext, UnlearningOutcome]]:
            cls._registry[method] = implementation
            return implementation
        return decorator

    @classmethod
    def create(cls, method: UnlearningMethod, config: StudyConfig, trainer: NetworkTrainer, store: NetworkStore) -> Unlearner[UnlearningContext, UnlearningOutcome]:
        if method not in cls._registry:
            raise ValueError(f"No unlearner is registered for the method {method.value}.")
        logger.debug(f"Unlearner factory selected the {method.value} implementation.")
        return cls._registry[method](config, trainer, store)
