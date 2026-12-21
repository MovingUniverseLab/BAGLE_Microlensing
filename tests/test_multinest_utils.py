import matplotlib.pyplot as plt
import pytest
from astropy.table import Table

pytest.importorskip("dynesty")
from bagle import multinest_utils


@pytest.mark.parametrize("log", [False, True])
def test_onedee_posterior(monkeypatch, log):
    """Render a weighted posterior on linear and logarithmic axes."""
    monkeypatch.setattr(plt, "show", lambda: None)
    tab = Table({"mass": [1., 2., 3.], "weights": [0.1, 0.3, 0.6]})
    try:
        multinest_utils.onedee_posterior(tab, "mass", log=log)
        assert plt.gca().get_xlabel() == "mass"
        assert plt.gca().get_xscale() == ("log" if log else "linear")
        plt.gcf().canvas.draw()
    finally:
        plt.close(1)
