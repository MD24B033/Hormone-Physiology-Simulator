"""Receptor binding and dose-response tests, against analytic results."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from hpa.core.solve import simulate
from hpa.models.binding import (
    ReceptorBinding,
    ReceptorBindingParams,
    equilibrium_complex,
    hill,
    occupancy,
    occupancy_at_half_response,
    occupancy_with_depletion,
    operational_ec50,
    operational_response,
    operational_system_emax,
    spare_receptor_fraction,
)


class TestOccupancy:
    """Equilibrium occupancy must equal the Langmuir isotherm L / (L + Kd)."""

    @pytest.mark.parametrize("kd", [0.001, 0.1, 1.0, 50.0])
    @pytest.mark.parametrize("ligand", [0.0, 0.01, 1.0, 10.0, 1000.0])
    def test_matches_langmuir(self, ligand: float, kd: float) -> None:
        assert occupancy(ligand, kd) == pytest.approx(ligand / (ligand + kd))

    def test_half_occupancy_at_kd(self) -> None:
        assert occupancy(2.5, 2.5) == pytest.approx(0.5)

    def test_zero_ligand_gives_zero_occupancy(self) -> None:
        assert occupancy(0.0, 1.0) == 0.0

    def test_saturates_at_one(self) -> None:
        assert occupancy(1e12, 1.0) == pytest.approx(1.0)

    def test_negative_ligand_clamped(self) -> None:
        assert occupancy(-1.0, 1.0) == 0.0

    @pytest.mark.parametrize("n", [0.5, 1.0, 2.0, 4.0])
    def test_hill_coefficient(self, n: float) -> None:
        ligand, kd = 3.0, 2.0
        expected = ligand**n / (ligand**n + kd**n)
        assert occupancy(ligand, kd, n) == pytest.approx(expected)

    def test_vectorised(self) -> None:
        ligands = np.array([0.0, 1.0, 10.0])
        result = occupancy(ligands, 1.0)
        assert isinstance(result, np.ndarray)
        assert np.allclose(result, [0.0, 0.5, 10.0 / 11.0])

    def test_no_overflow_at_extremes(self) -> None:
        assert occupancy(1e200, 1.0, n=4.0) == pytest.approx(1.0)
        assert occupancy(1e-200, 1.0, n=4.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(("kd", "n"), [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0)])
    def test_invalid_parameters(self, kd: float, n: float) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            occupancy(1.0, kd, n)


class TestDepletion:
    """With ligand depletion the equilibrium is the root of the binding quadratic."""

    @pytest.mark.parametrize("ligand_total", [0.1, 1.0, 5.0, 100.0])
    def test_matches_numerical_root(self, ligand_total: float) -> None:
        r_total, kd = 2.0, 0.5

        def residual(bound: float) -> float:
            # Mass action at equilibrium: (L - LR)(R - LR) = Kd * LR
            return (ligand_total - bound) * (r_total - bound) - kd * bound

        numeric = brentq(residual, 0.0, min(ligand_total, r_total), xtol=1e-15, rtol=1e-15)
        assert equilibrium_complex(ligand_total, r_total, kd) == pytest.approx(numeric, rel=1e-9)

    def test_complex_cannot_exceed_either_total(self) -> None:
        bound = float(equilibrium_complex(0.5, 100.0, 1e-6))
        assert bound <= 0.5 + 1e-12

    def test_reduces_to_langmuir_when_ligand_is_in_excess(self) -> None:
        # With receptor concentration far below ligand, depletion is negligible.
        ligand, r_total, kd = 100.0, 1e-6, 1.0
        assert occupancy_with_depletion(ligand, r_total, kd) == pytest.approx(
            occupancy(ligand, kd), rel=1e-5
        )

    def test_depletion_lowers_occupancy(self) -> None:
        ligand, r_total, kd = 1.0, 1.0, 0.5
        assert occupancy_with_depletion(ligand, r_total, kd) < occupancy(ligand, kd)


class TestHill:
    """The Hill curve is half-maximal at EC50 by construction."""

    @pytest.mark.parametrize("n", [0.5, 1.0, 2.0, 4.0])
    @pytest.mark.parametrize("ec50", [0.01, 1.0, 250.0])
    def test_half_maximal_at_ec50(self, ec50: float, n: float) -> None:
        emax = 7.5
        assert hill(ec50, emax, ec50, n) == pytest.approx(emax / 2.0)

    def test_approaches_emax(self) -> None:
        assert hill(1e9, 2.0, 1.0) == pytest.approx(2.0, rel=1e-8)

    def test_zero_at_zero_dose(self) -> None:
        assert hill(0.0, 2.0, 1.0) == 0.0

    def test_steeper_hill_is_more_switch_like(self) -> None:
        shallow = hill(0.5, 1.0, 1.0, n=1.0)
        steep = hill(0.5, 1.0, 1.0, n=4.0)
        assert steep < shallow, "a steep curve sits lower below the EC50"


class TestOperationalModel:
    """The operational model's EC50 and system maximum follow analytically."""

    @pytest.mark.parametrize("tau", [0.1, 1.0, 3.0, 10.0, 100.0])
    def test_system_emax_is_the_plateau(self, tau: float) -> None:
        emax, ka = 1.0, 2.0
        plateau = operational_response(1e12, emax, ka, tau)
        assert plateau == pytest.approx(operational_system_emax(emax, tau), rel=1e-8)

    @pytest.mark.parametrize("tau", [0.1, 1.0, 3.0, 10.0, 100.0])
    @pytest.mark.parametrize("n", [1.0, 0.7, 2.0])
    def test_response_at_ec50_is_half_the_system_maximum(self, tau: float, n: float) -> None:
        emax, ka = 3.0, 1.7
        ec50 = operational_ec50(ka, tau, n)
        assert operational_response(ec50, emax, ka, tau, n) == pytest.approx(
            operational_system_emax(emax, tau, n) / 2.0, rel=1e-10
        )

    @pytest.mark.parametrize("tau", [0.5, 1.0, 9.0])
    def test_ec50_formula_for_unit_slope(self, tau: float) -> None:
        ka = 4.0
        assert operational_ec50(ka, tau, 1.0) == pytest.approx(ka / (1.0 + tau))

    def test_zero_dose_gives_zero_response(self) -> None:
        assert operational_response(0.0, 1.0, 1.0, 5.0) == 0.0

    def test_vectorised(self) -> None:
        doses = np.array([0.0, 1.0, 1e6])
        result = operational_response(doses, 1.0, 1.0, 4.0)
        assert isinstance(result, np.ndarray)
        assert result[0] == 0.0
        assert result[-1] == pytest.approx(operational_system_emax(1.0, 4.0))

    def test_monotonic_in_dose(self) -> None:
        doses = np.logspace(-3, 3, 50)
        response = np.asarray(operational_response(doses, 1.0, 1.0, 3.0))
        assert np.all(np.diff(response) > 0)

    @pytest.mark.parametrize(
        ("ka", "tau", "n"), [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 0.0)]
    )
    def test_invalid_parameters(self, ka: float, tau: float, n: float) -> None:
        with pytest.raises(ValueError):
            operational_response(1.0, 1.0, ka, tau, n)


class TestSpareReceptors:
    """A receptor reserve must emerge from the transducer ratio, not from special cases."""

    @pytest.mark.parametrize(("tau", "expected"), [(1.0, 1 / 3), (3.0, 1 / 5), (9.0, 1 / 11)])
    def test_occupancy_at_half_response(self, tau: float, expected: float) -> None:
        assert occupancy_at_half_response(tau) == pytest.approx(expected)

    def test_high_tau_means_most_receptors_are_spare(self) -> None:
        assert spare_receptor_fraction(9.0) == pytest.approx(1.0 - 1 / 11)
        assert spare_receptor_fraction(99.0) > 0.98

    def test_no_reserve_when_tau_is_small(self) -> None:
        # With tau well below 1 the half-maximal response needs most receptors occupied.
        assert occupancy_at_half_response(0.01) > 0.49

    def test_ec50_always_lies_below_ka(self) -> None:
        # True for any positive tau, which is why the EC50 alone does not establish a
        # reserve; the size of the shift is what matters.
        ka = 1.0
        assert operational_ec50(ka, 9.0) < ka / 5
        assert operational_ec50(ka, 0.1) > ka / 2

    def test_losing_receptors_shifts_ec50_before_it_lowers_the_maximum(self) -> None:
        # Halving receptor density halves tau. With a large reserve the achievable
        # maximum barely moves while the EC50 roughly doubles: the signature of spare
        # receptors, and the demonstration the Receptor Lab page is built around.
        emax, ka, tau = 1.0, 1.0, 20.0
        full_max = operational_system_emax(emax, tau)
        half_max = operational_system_emax(emax, tau / 2)
        assert half_max / full_max > 0.95
        assert operational_ec50(ka, tau / 2) / operational_ec50(ka, tau) == pytest.approx(
            (1 + tau) / (1 + tau / 2), rel=1e-12
        )

    def test_without_reserve_receptor_loss_costs_maximum_response(self) -> None:
        emax, tau = 1.0, 0.2
        ratio = operational_system_emax(emax, tau / 2) / operational_system_emax(emax, tau)
        assert ratio < 0.6


class TestBindingModel:
    """The mass-action ODE must relax to the analytic equilibrium."""

    def test_equilibrium_matches_langmuir(self) -> None:
        params = ReceptorBindingParams(k_on=600.0, k_off=3.6, r_total=1.0, ligand=0.0054)
        model = ReceptorBinding(params, name="tr")
        solution = simulate(model, t_end=50.0)
        expected = params.r_total * occupancy(params.ligand, model.kd)
        assert solution.final()[0] == pytest.approx(expected, rel=1e-8)

    def test_equilibrium_matches_quadratic_with_depletion(self) -> None:
        params = ReceptorBindingParams(k_on=12.0, k_off=3.6, r_total=1.0, ligand=1.0)
        model = ReceptorBinding(params, name="ir", deplete_ligand=True)
        solution = simulate(model, t_end=100.0)
        expected = equilibrium_complex(params.ligand, params.r_total, model.kd)
        assert solution.final()[0] == pytest.approx(expected, rel=1e-8)

    def test_steady_state_solver_agrees_with_integration(self) -> None:
        model = ReceptorBinding(
            ReceptorBindingParams(k_on=600.0, k_off=3.6, r_total=1.0, ligand=0.0054), name="tr"
        )
        result = model.steady_state()
        assert result.success
        assert result.y[0] == pytest.approx(simulate(model, t_end=50.0).final()[0], rel=1e-8)

    def test_kd_definition(self) -> None:
        model = ReceptorBinding(ReceptorBindingParams(k_on=600.0, k_off=3.6), name="tr")
        assert model.kd == pytest.approx(0.006)

    def test_equilibrium_occupancy_helper(self) -> None:
        model = ReceptorBinding(
            ReceptorBindingParams(k_on=600.0, k_off=3.6, ligand=0.006), name="tr"
        )
        assert model.equilibrium_occupancy() == pytest.approx(0.5)

    def test_occupancy_never_exceeds_one(self) -> None:
        model = ReceptorBinding(
            ReceptorBindingParams(k_on=600.0, k_off=3.6, r_total=1.0, ligand=100.0), name="tr"
        )
        solution = simulate(model, t_end=10.0)
        assert np.all(solution.outputs()["tr_occupancy"] <= 1.0 + 1e-9)

    def test_complex_stays_non_negative(self) -> None:
        model = ReceptorBinding(ReceptorBindingParams(ligand=0.0), name="tr")
        solution = simulate(model, t_end=10.0)
        assert np.all(solution.y >= 0.0)

    def test_outputs_and_units(self) -> None:
        model = ReceptorBinding(ReceptorBindingParams(), name="tr")
        solution = simulate(model, t_end=1.0, n_points=4)
        assert set(solution.outputs()) == {"tr_occupancy", "tr_free_ligand"}
        assert model.output_units()["tr_occupancy"] == "dimensionless"

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in ReceptorBinding().latex())
