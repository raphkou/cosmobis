import numpy as np
import pytest

from tests.reference.synthetic import SETUPS, synthetic_backend, synthetic_cls, synthetic_survey, synthetic_tracers

import cosmobis as cb


@pytest.fixture(params=SETUPS, scope="module")
def setup_name(request):
    """Name of each synthetic setup in turn.

    Parameters
    ----------
    request : FixtureRequest
        pytest request; request.param is the setup name.
    """
    return request.param


@pytest.fixture(scope="session")
def model():
    """Model on the synthetic tabulated cosmology."""
    return cb.Model(synthetic_backend())


@pytest.fixture(scope="module")
def tracers(setup_name):
    """Tracers of the setup, by label (G0, G1, ... and S0, S1, ...).

    Parameters
    ----------
    setup_name : str
        Name of the setup.
    """
    return synthetic_tracers(setup_name)


@pytest.fixture(scope="module")
def cls(model, tracers):
    """Linear Limber power spectra of the tracers, l = 2 ... 250.

    Parameters
    ----------
    model : Model
        Synthetic model.
    tracers : dict
        {label: Tracer} of the setup.
    """
    return synthetic_cls(model.backend, tracers, np.arange(2, 251))


@pytest.fixture(scope="module")
def survey(tracers):
    """Sky fraction and noise of the setup.

    Parameters
    ----------
    tracers : dict
        {label: Tracer} of the setup.
    """
    return synthetic_survey(tracers)
