"""Receptor dynamics tests."""

from __future__ import annotations

import numpy as np
import pytest

from hpa.core.solve import simulate
from hpa.models.binding import occupancy, operational_system_emax
from hpa.models.receptor_dynamics import ReceptorDynamics, ReceptorDynamicsParams


def receptor(**overrides: float) -> ReceptorDynamics:
    """Return a receptor dynamics model with optional parameter overrides.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    ReceptorDynamics
        The model.
    """
    return ReceptorDynamics(ReceptorDynamicsParams(**overrides), name="r")


class TestSteadyState:
    """The closed-form steady state must match the numerical one."""

    def test_unstimulated_surface_density(self) -> None:
        # With no ligand there is no internalisation, so the balance is synthesis
        # against degradation, scaled by the up-regulated synthesis modulator.
        model = receptor(ligand=0.0)
        surface, internal, u, sigma = model.analytic_steady_state()
        expected_u = model.u_infinity(0.0)
        assert surface == pytest.approx(model.params.k_syn * expected_u / model.params.k_deg)
        assert internal == 0.0
        assert u == pytest.approx(expected_u)
        assert sigma == pytest.approx(1.0)

    def test_unstimulated_receptor_is_upregulated(self) -> None:
        # Removing the ligand must raise receptor number relative to baseline.
        assert receptor(ligand=0.0).analytic_steady_state()[0] > (
            receptor().analytic_steady_state()[0]
        )

    def test_numerical_matches_analytic(self) -> None:
        model = receptor()
        result = model.steady_state()
        assert result.success
        assert np.allclose(result.y, model.analytic_steady_state(), rtol=1e-8)

    def test_integration_converges_to_analytic(self) -> None:
        model = receptor()
        solution = simulate(model, t_end=2000.0)
        assert np.allclose(solution.final(), model.analytic_steady_state(), rtol=1e-5)

    def test_recycling_reduces_net_loss(self) -> None:
        # Receptors that are recycled rather than degraded cost less at steady state.
        recycled = receptor(k_rec=1.0, k_deg_internal=0.01).analytic_steady_state()[0]
        degraded = receptor(k_rec=0.01, k_deg_internal=1.0).analytic_steady_state()[0]
        assert recycled > degraded

    def test_internalised_pool_scales_with_occupancy(self) -> None:
        low = receptor(ligand=0.0006).analytic_steady_state()[1]
        high = receptor(ligand=0.06).analytic_steady_state()[1]
        assert high > low

    def test_states_start_at_steady_state(self) -> None:
        model = receptor()
        assert np.allclose(model.rhs(0.0, model.initial_state()), 0.0, atol=1e-12)


class TestDownregulation:
    """Sustained stimulation must reduce receptor number."""

    def test_high_ligand_lowers_surface_density(self) -> None:
        baseline = receptor().analytic_steady_state()[0]
        stimulated = receptor(ligand=1.0).analytic_steady_state()[0]
        assert stimulated < baseline

    def test_synthesis_modulator_falls_with_occupancy(self) -> None:
        model = receptor()
        assert model.u_infinity(0.0) > model.u_infinity(model.params.rho_reference)
        assert model.u_infinity(model.params.rho_reference) > model.u_infinity(1.0)

    def test_modulator_is_unity_at_reference_occupancy(self) -> None:
        model = receptor()
        assert model.u_infinity(model.params.rho_reference) == pytest.approx(1.0)

    def test_downregulation_is_slower_than_desensitisation(self) -> None:
        # Separating the timescales is the point of having both states.
        model = receptor()
        assert model.params.tau_up > 10 * model.params.tau_des

    def test_receptor_number_falls_over_hours_not_minutes(self) -> None:
        # Start from the normal baseline, then expose the receptor to a high ligand
        # concentration: receptor number must fall gradually, not abruptly.
        start = receptor().initial_state()
        stimulated = receptor(ligand=1.0)
        early = simulate(stimulated, t_end=0.5, y0=start).final()[0]
        late = simulate(stimulated, t_end=200.0, y0=start).final()[0]
        assert start[0] > early > late
        assert (start[0] - early) < 0.2 * (start[0] - late)


class TestDesensitisation:
    """Coupling efficiency falls with occupancy on a fast timescale."""

    def test_sigma_infinity_bounds(self) -> None:
        model = receptor()
        assert model.sigma_infinity(0.0) == pytest.approx(1.0)
        assert model.sigma_infinity(1.0) < 1.0
        assert model.sigma_infinity(1e6) == pytest.approx(1.0 - model.params.d_max, abs=1e-6)

    def test_sigma_decreases_monotonically(self) -> None:
        model = receptor()
        values = [model.sigma_infinity(rho) for rho in (0.0, 0.25, 0.5, 0.75, 1.0)]
        assert values == sorted(values, reverse=True)

    def test_desensitisation_proceeds_on_its_own_timescale(self) -> None:
        # Start from the normal baseline and raise the ligand concentration.
        start = receptor().initial_state()
        stimulated = receptor(ligand=1.0, tau_des=1.0)
        solution = simulate(stimulated, t_end=5.0, y0=start, n_points=50)
        coupling = solution.state("r_coupling")
        assert coupling[-1] < coupling[0]
        # Five time constants in, it should be almost all of the way there.
        target = stimulated.sigma_infinity(stimulated.occupancy())
        assert abs(coupling[-1] - target) < 0.05 * abs(coupling[0] - target)

    def test_resensitisation_on_ligand_withdrawal(self) -> None:
        stimulated = receptor(ligand=1.0)
        withdrawn = receptor(ligand=0.0)
        start = stimulated.initial_state()
        recovered = simulate(withdrawn, t_end=48.0, y0=start).final()
        assert recovered[3] > start[3]
        assert recovered[3] == pytest.approx(1.0, abs=1e-3)

    def test_no_desensitisation_when_d_max_is_zero(self) -> None:
        model = receptor(d_max=0.0, ligand=1.0)
        assert model.sigma_infinity(1.0) == pytest.approx(1.0)


class TestSensitivityAndResponse:
    """The sensitivity multiplier and the transducer ratio."""

    def test_transducer_ratio_definition(self) -> None:
        model = receptor()
        surface, _, _, sigma = model.analytic_steady_state()
        assert model.transducer_ratio(surface, sigma) == pytest.approx(
            model.params.sensitivity * sigma * surface / model.params.k_e
        )

    def test_sensitivity_scales_the_transducer_ratio(self) -> None:
        full = receptor()
        halved = receptor(sensitivity=0.5)
        state = full.initial_state()
        assert halved.transducer_ratio(state[0], state[3]) == pytest.approx(
            0.5 * full.transducer_ratio(state[0], state[3])
        )

    def test_lower_sensitivity_lowers_response(self) -> None:
        full = receptor()
        resistant = receptor(sensitivity=0.2)
        state = full.initial_state()
        assert resistant.response(state) < full.response(state)

    def test_zero_sensitivity_abolishes_response(self) -> None:
        model = receptor(sensitivity=0.0)
        assert model.response(model.initial_state()) == 0.0

    def test_response_is_bounded_by_the_system_maximum(self) -> None:
        model = receptor()
        state = model.initial_state()
        tau = model.transducer_ratio(state[0], state[3])
        assert model.response(state) <= operational_system_emax(model.params.emax, tau) + 1e-12

    def test_hormone_resistance_needs_a_large_sensitivity_drop(self) -> None:
        # With a receptor reserve, a modest fall in sensitivity barely dents the
        # response; this is why receptor resistance syndromes need severe defects.
        full = receptor(k_e=0.05)  # tau of about 15 at baseline: a large reserve
        state = full.initial_state()
        mild = receptor(k_e=0.05, sensitivity=0.7).response(state)
        severe = receptor(k_e=0.05, sensitivity=0.05).response(state)
        assert mild > 0.9 * full.response(state)
        assert severe < 0.6 * full.response(state)


class TestOccupancyAlgebra:
    """Occupancy is algebraic, matching the binding module."""

    def test_matches_langmuir(self) -> None:
        model = receptor()
        assert model.occupancy() == pytest.approx(occupancy(model.params.ligand, model.params.kd))

    def test_explicit_ligand_argument(self) -> None:
        model = receptor()
        assert model.occupancy(model.params.kd) == pytest.approx(0.5)

    def test_zero_ligand(self) -> None:
        assert receptor().occupancy(0.0) == 0.0


class TestModelPlumbing:
    """States, outputs and metadata."""

    def test_state_names(self) -> None:
        model = receptor()
        assert model.state_names == (
            "r_surface",
            "r_internal",
            "r_synthesis_modulator",
            "r_coupling",
        )

    def test_outputs(self) -> None:
        model = receptor()
        solution = simulate(model, t_end=10.0, n_points=5)
        outputs = solution.outputs()
        assert set(outputs) == {
            "r_occupancy",
            "r_total",
            "r_transducer_ratio",
            "r_response",
        }
        assert outputs["r_total"].shape == solution.t.shape

    def test_output_response_matches_the_scalar_method(self) -> None:
        model = receptor()
        solution = simulate(model, t_end=10.0, n_points=5)
        assert solution.outputs()["r_response"][-1] == pytest.approx(
            model.response(solution.final())
        )

    def test_states_stay_non_negative(self) -> None:
        solution = simulate(receptor(ligand=5.0), t_end=500.0)
        assert np.all(solution.y >= -1e-9)

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in receptor().latex())

    def test_frame_export(self) -> None:
        frame = simulate(receptor(), t_end=10.0, n_points=4).to_frame()
        assert "r_surface [nmol/L]" in frame.columns
        assert "r_response [dimensionless]" in frame.columns
