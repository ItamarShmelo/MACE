"""Every matrix calculation is logged to logs/compton_multigroup_<pid>.log in the current directory."""

import os

import compton_matrix as cm
import numpy as np
import pytest

BOUNDARIES = np.array([1.0, 10.0, 100.0]) * cm.kev
T = 10.0 * cm.kev_kelvin


def compute_deterministic():
    multigroup = cm.ComptonMultigroupKernel(BOUNDARIES, cm.UniformWeightFunction())
    return multigroup.compute_sigma_and_dsigma_dT(cm.ComptonKernelSolver(), T=T)[0]


def compute_monte_carlo():
    config = cm.MCIntegrationConfig(num_samples=1000, seed=1)
    return cm.ComptonMonteCarloKernel(BOUNDARIES, cm.UniformWeightFunction(), config).compute_sigma_matrix(T)


@pytest.mark.parametrize(
    "tag,compute", [("deterministic", compute_deterministic), ("monte_carlo", compute_monte_carlo)]
)
def test_log_is_written_to_logs_directory(tmp_path, monkeypatch, tag, compute):
    monkeypatch.chdir(tmp_path)
    compute()
    compute()
    assert [path.name for path in tmp_path.iterdir()] == ["logs"]
    log = tmp_path / "logs" / f"compton_multigroup_{os.getpid()}.log"
    lines = log.read_text().splitlines()
    assert len(lines) == 4
    assert all(f"[compton] {tag}: " in line for line in lines)


def test_calculation_works_without_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").write_text("not a directory")
    assert np.all(np.diag(compute_deterministic()) > 0)
    assert (tmp_path / "logs").read_text() == "not a directory"
