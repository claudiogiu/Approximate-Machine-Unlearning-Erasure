from typing import Protocol, TypeVar

ArrayT = TypeVar("ArrayT")
ContextT = TypeVar("ContextT", contravariant=True)
OutcomeT = TypeVar("OutcomeT", covariant=True)


class Classifier(Protocol[ArrayT]):
    """
    Interface for any trained model that assigns class probabilities to a
    batch of inputs, so that every compared model is evaluated through
    the same entry point.

    Attributes:
        None.

    Methods:
        probabilities(inputs: ArrayT) -> ArrayT:
            Returns the class probabilities of every input.
    """

    def probabilities(self, inputs: ArrayT) -> ArrayT: ...


class Unlearner(Protocol[ContextT, OutcomeT]):
    """
    Interface for removing the influence of a forget set from a trained
    model, so that exact and approximate methods are compared on the same
    request and through the same entry point.

    Attributes:
        None.

    Methods:
        unlearn(context: ContextT) -> OutcomeT:
            Returns the model after the removal together with the cost of the removal.
    """

    def unlearn(self, context: ContextT) -> OutcomeT: ...
