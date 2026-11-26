import pytest

from blueprint.models import ScriptedChatModel


@pytest.fixture
def scripted():
    """Build a model_for(role) that serves scripted messages per role and records what each model saw."""

    def make(**scripts):
        models = {role: ScriptedChatModel(script=list(msgs)) for role, msgs in scripts.items()}

        def model_for(role):
            return models[role]

        model_for.models = models
        return model_for

    return make
