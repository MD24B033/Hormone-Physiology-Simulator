r"""Receptor dynamics: synthesis, degradation, internalisation and desensitisation.

Receptor number is not a constant. Receptors are synthesised and degraded continuously,
occupied receptors are internalised, and prolonged stimulation both desensitises the
existing pool and suppresses the synthesis of new receptors. Those three processes run on
different timescales, and the model keeps them separate because their separation is what
produces the characteristic behaviour: a response that fades over minutes to hours while
receptor number falls over hours to days.

State vector
------------

.. math::

    \frac{dR_s}{dt} &= k_{syn}u + k_{rec}R_i - \left(k_{deg} + k_{int}\rho\right)R_s \\
    \frac{dR_i}{dt} &= k_{int}\rho R_s - \left(k_{rec} + k_{deg,i}\right)R_i \\
    \frac{du}{dt}   &= \frac{u_\infty(\rho) - u}{\tau_{up}},
                       \quad u_\infty(\rho) = \frac{K_{up} + \rho_{ref}}{K_{up} + \rho} \\
    \frac{d\sigma}{dt} &= \frac{\sigma_\infty(\rho) - \sigma}{\tau_{des}},
                       \quad \sigma_\infty(\rho) = 1 - d_{max}\frac{\rho^{h}}{K_{des}^{h}+\rho^{h}}

:math:`R_s` is the surface (signalling-competent) pool and :math:`R_i` the internalised
pool, which is either recycled at :math:`k_{rec}` or degraded at :math:`k_{deg,i}`.
Occupancy :math:`\rho = [L]/([L]+K_d)` is algebraic: binding equilibrates in seconds to
minutes, far faster than anything else here, so it is treated as instantaneous.

:math:`u` is a slow modulator of synthesis, normalised so that :math:`u_\infty = 1` at the
reference occupancy: chronic under-stimulation pushes it above 1 (up-regulation, as in
denervation supersensitivity) and chronic over-stimulation below 1 (down-regulation, as in
the desensitisation of insulin receptors in hyperinsulinaemia). :math:`\sigma` is the
faster loss of coupling efficiency -- receptor phosphorylation and arrestin binding --
which does not change receptor number at all.

Coupling to response
--------------------

The two dynamic quantities feed the operational model through the transducer ratio:

.. math::

    \tau_{\mathrm{eff}} = s\,\sigma\,\frac{R_s}{K_E}

where :math:`s` is the user-facing **receptor sensitivity** multiplier, 1 at normal. A
single number therefore captures post-receptor resistance, and it is the parameter the
receptor-resistance scenario changes. Because response depends on :math:`\tau` and not on
occupancy directly, a system with a receptor reserve absorbs a large fall in
:math:`R_s` with little loss of maximal response; see :mod:`hpa.models.binding`.

Steady state
------------
Setting the derivatives to zero gives a closed form, used to initialise the model and as
the reference the numerical solver is tested against:

.. math::

    R_s^* = \frac{k_{syn}u_\infty(\rho)}
                 {k_{deg} + k_{int}\rho\,\dfrac{k_{deg,i}}{k_{rec}+k_{deg,i}}},
    \qquad R_i^* = \frac{k_{int}\rho R_s^*}{k_{rec}+k_{deg,i}}

Only the fraction of internalised receptors that is degraded rather than recycled appears
as a net loss, which is why recycling-dominated receptors tolerate heavy internalisation.

Defaults describe a receptor with a surface half-life of about 14 hours, in the range
measured for the glucocorticoid and insulin receptors.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param
from hpa.models.binding import occupancy, operational_response

__all__ = ["ReceptorDynamics", "ReceptorDynamicsParams"]

Array = npt.NDArray[np.float64]


class ReceptorDynamicsParams(ParamSet):
    """Parameters of the receptor dynamics model."""

    k_syn: float = param(
        0.1,
        unit="nmol/(L*h)",
        bounds=(0.001, 10.0),
        gt=0.0,
        log_scale=True,
        description="Zero-order synthesis rate of new surface receptors.",
        source="Set with k_deg so that the baseline surface density is 1 nmol/L.",
    )
    k_deg: float = param(
        0.05,
        unit="1/h",
        bounds=(0.005, 1.0),
        gt=0.0,
        log_scale=True,
        description="First-order degradation rate of surface receptors.",
        source="Receptor half-life of ~14 h; measured values for the glucocorticoid and "
        "insulin receptors are 9-20 h.",
    )
    k_int: float = param(
        0.5,
        unit="1/h",
        bounds=(0.0, 10.0),
        ge=0.0,
        description="Internalisation rate of occupied receptors, at full occupancy.",
        source="Ligand-induced endocytosis proceeds over minutes to an hour.",
    )
    k_rec: float = param(
        0.2,
        unit="1/h",
        bounds=(0.0, 10.0),
        ge=0.0,
        description="Recycling rate of internalised receptors back to the surface.",
        source="Most internalised receptor is recycled rather than degraded.",
    )
    k_deg_internal: float = param(
        0.05,
        unit="1/h",
        bounds=(0.0, 5.0),
        ge=0.0,
        description="Degradation rate of internalised receptors.",
        source="Chosen so that 20% of internalised receptor is degraded per cycle.",
    )
    kd: float = param(
        0.006,
        unit="nmol/L",
        bounds=(1e-5, 100.0),
        gt=0.0,
        log_scale=True,
        description="Equilibrium dissociation constant of the ligand for the receptor.",
        source="Receptor-specific; see config/receptors.yaml.",
    )
    ligand: float = param(
        0.0054,
        unit="nmol/L",
        bounds=(0.0, 100.0),
        ge=0.0,
        description="Free ligand concentration, held constant unless driven externally.",
        source="Baseline free hormone concentration from config/hormones.yaml.",
    )
    rho_reference: float = param(
        0.47,
        unit="dimensionless",
        bounds=(0.01, 0.99),
        gt=0.0,
        description="Occupancy at which synthesis is neither up- nor down-regulated.",
        source="The baseline occupancy the receptor normally sits at.",
    )
    k_up: float = param(
        0.5,
        unit="dimensionless",
        bounds=(0.01, 10.0),
        gt=0.0,
        description="Half-constant of the occupancy dependence of synthesis.",
        source="Phenomenological; sets how strongly synthesis responds to occupancy.",
    )
    tau_up: float = param(
        24.0,
        unit="h",
        bounds=(1.0, 336.0),
        gt=0.0,
        log_scale=True,
        description="Time constant of the slow up- and down-regulation of synthesis.",
        source="Transcriptional regulation of receptor number takes a day or more.",
    )
    d_max: float = param(
        0.5,
        unit="dimensionless",
        bounds=(0.0, 0.95),
        ge=0.0,
        description="Maximal fractional loss of coupling efficiency on desensitisation.",
        source="Phenomenological.",
    )
    k_des: float = param(
        0.5,
        unit="dimensionless",
        bounds=(0.01, 1.0),
        gt=0.0,
        description="Occupancy giving half-maximal desensitisation.",
        source="Phenomenological.",
    )
    h_des: float = param(
        2.0,
        unit="dimensionless",
        bounds=(0.5, 6.0),
        gt=0.0,
        description="Hill coefficient of the desensitisation curve.",
        source="Phenomenological.",
    )
    tau_des: float = param(
        1.0,
        unit="h",
        bounds=(0.05, 48.0),
        gt=0.0,
        log_scale=True,
        description="Time constant of desensitisation and resensitisation.",
        source="Receptor phosphorylation and arrestin recruitment act within minutes to "
        "hours, far faster than changes in receptor number.",
    )
    k_e: float = param(
        0.25,
        unit="nmol/L",
        bounds=(0.001, 10.0),
        gt=0.0,
        log_scale=True,
        description="Receptor density giving half-maximal transduction; tau = R_s / K_E.",
        source="Set so that the baseline transducer ratio matches config/receptors.yaml.",
    )
    sensitivity: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="User-facing receptor sensitivity multiplier; 1 is normal. Values "
        "below 1 represent post-receptor resistance.",
        source="The handle the receptor-resistance scenario turns.",
    )
    emax: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.1, 10.0),
        gt=0.0,
        description="Maximal response of the transduction machinery.",
        source="Normalised to 1; downstream effects scale it.",
    )
    hill_n: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.5, 4.0),
        gt=0.0,
        description="Slope factor of the operational model.",
        source="1 unless a steeper transduction step is being represented.",
    )


class ReceptorDynamics(ODEModel):
    """Receptor turnover, internalisation and desensitisation driven by occupancy.

    Parameters
    ----------
    params : ReceptorDynamicsParams, optional
        Model parameters.
    name : str
        Identifier for this receptor.
    unit : str
        Concentration unit of the receptor pools.
    time_unit : str
        Time unit of the rate constants.
    prefix_states : bool
        Whether to prefix state and output names with the receptor name. True when the
        model stands alone, so that names are self-describing; False inside a composite
        system, which namespaces them already and would otherwise produce names like
        ``tr.tr_surface``.
    """

    description = "Receptor synthesis, degradation, internalisation and desensitisation."

    def __init__(
        self,
        params: ReceptorDynamicsParams | None = None,
        *,
        name: str = "receptor",
        unit: str = "nmol/L",
        time_unit: str = "h",
        prefix_states: bool = True,
    ) -> None:
        self.params = params or ReceptorDynamicsParams()
        self.name = name
        self.unit = unit
        self.time_unit = time_unit
        self.prefix_states = prefix_states

    @property
    def prefix(self) -> str:
        """Return the prefix applied to state and output names.

        Returns
        -------
        str
            ``"<name>_"`` when prefixing is on, otherwise an empty string.
        """
        return f"{self.name}_" if self.prefix_states else ""

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the four-state specification, initialised at the analytic steady state.

        Returns
        -------
        tuple of StateSpec
            Surface receptors, internalised receptors, the synthesis modulator and the
            desensitisation gain.
        """
        surface, internal, u, sigma = self.analytic_steady_state()
        return (
            StateSpec(
                name=f"{self.prefix}surface",
                unit=self.unit,
                initial=surface,
                description="Surface, signalling-competent receptor concentration.",
                latex=r"R_s",
            ),
            StateSpec(
                name=f"{self.prefix}internal",
                unit=self.unit,
                initial=internal,
                description="Internalised receptor concentration.",
                latex=r"R_i",
            ),
            StateSpec(
                name=f"{self.prefix}synthesis_modulator",
                unit="dimensionless",
                initial=u,
                description="Slow modulator of receptor synthesis; 1 at reference occupancy.",
                latex=r"u",
            ),
            StateSpec(
                name=f"{self.prefix}coupling",
                unit="dimensionless",
                initial=sigma,
                description="Coupling efficiency; falls on desensitisation.",
                latex=r"\sigma",
            ),
        )

    # ------------------------------------------------------------------ algebra

    def occupancy(self, ligand: float | None = None) -> float:
        """Return fractional occupancy at the given or configured ligand concentration.

        Parameters
        ----------
        ligand : float, optional
            Free ligand concentration; defaults to the configured value.

        Returns
        -------
        float
            Fractional occupancy.
        """
        value = self.driven("ligand", self.params.ligand) if ligand is None else ligand
        return float(occupancy(value, self.params.kd))

    def u_infinity(self, rho: float) -> float:
        """Return the steady-state synthesis modulator at a given occupancy.

        Parameters
        ----------
        rho : float
            Fractional occupancy.

        Returns
        -------
        float
            ``(K_up + rho_ref) / (K_up + rho)``, which is 1 at the reference occupancy.
        """
        return (self.params.k_up + self.params.rho_reference) / (self.params.k_up + rho)

    def sigma_infinity(self, rho: float) -> float:
        """Return the steady-state coupling efficiency at a given occupancy.

        Parameters
        ----------
        rho : float
            Fractional occupancy.

        Returns
        -------
        float
            ``1 - d_max rho^h / (K_des^h + rho^h)``.
        """
        return 1.0 - self.params.d_max * float(occupancy(rho, self.params.k_des, self.params.h_des))

    def transducer_ratio(self, surface: float, coupling: float) -> float:
        """Return the effective transducer ratio.

        Parameters
        ----------
        surface : float
            Surface receptor concentration.
        coupling : float
            Coupling efficiency.

        Returns
        -------
        float
            ``s * sigma * R_s / K_E``.
        """
        return self.params.sensitivity * coupling * surface / self.params.k_e

    def response(self, y: Array, ligand: float | None = None) -> float:
        """Return the operational-model response for a given state.

        Parameters
        ----------
        y : numpy.ndarray
            State vector.
        ligand : float, optional
            Free ligand concentration; defaults to the configured value.

        Returns
        -------
        float
            The response, on the scale set by ``emax``.
        """
        value = self.driven("ligand", self.params.ligand) if ligand is None else ligand
        tau = self.transducer_ratio(float(y[0]), float(y[3]))
        if tau <= 0.0:
            return 0.0
        return float(
            operational_response(value, self.params.emax, self.params.kd, tau, self.params.hill_n)
        )

    def analytic_steady_state(
        self, ligand: float | None = None
    ) -> tuple[float, float, float, float]:
        """Return the closed-form steady state at constant ligand.

        Parameters
        ----------
        ligand : float, optional
            Free ligand concentration; defaults to the configured value.

        Returns
        -------
        tuple of float
            ``(R_s, R_i, u, sigma)`` at steady state.
        """
        p = self.params
        rho = self.occupancy(ligand)
        u = self.u_infinity(rho)
        sigma = self.sigma_infinity(rho)
        recycle_total = p.k_rec + p.k_deg_internal
        # Only the degraded fraction of the internalised pool is a net loss; the rest
        # returns to the surface.
        net_internalisation = (
            p.k_int * rho * p.k_deg_internal / recycle_total if recycle_total > 0 else 0.0
        )
        surface = p.k_syn * u / (p.k_deg + net_internalisation)
        internal = p.k_int * rho * surface / recycle_total if recycle_total > 0 else 0.0
        return surface, internal, u, sigma

    # ------------------------------------------------------------------ dynamics

    def rhs(self, t: float, y: Array) -> Array:
        """Return the derivatives of the four states.

        Parameters
        ----------
        t : float
            Time, unused: ligand is a parameter unless the model is driven externally.
        y : numpy.ndarray
            State vector ``[R_s, R_i, u, sigma]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        del t
        p = self.params
        surface = max(float(y[0]), 0.0)
        internal = max(float(y[1]), 0.0)
        u = max(float(y[2]), 0.0)
        sigma = max(float(y[3]), 0.0)
        rho = self.occupancy()

        d_surface = p.k_syn * u + p.k_rec * internal - (p.k_deg + p.k_int * rho) * surface
        d_internal = p.k_int * rho * surface - (p.k_rec + p.k_deg_internal) * internal
        d_u = (self.u_infinity(rho) - u) / p.tau_up
        d_sigma = (self.sigma_infinity(rho) - sigma) / p.tau_des
        return np.array([d_surface, d_internal, d_u, d_sigma], dtype=float)

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return occupancy, total receptor, transducer ratio and response.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time, unused.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            Derived quantities over the trajectory.
        """
        del t
        p = self.params
        states = np.asarray(y, dtype=float)
        surface, internal, coupling = states[0], states[1], states[3]
        rho = self.occupancy()
        tau = np.asarray(p.sensitivity * coupling * surface / p.k_e, dtype=float)
        # The operational model with a scalar ligand concentration: only tau varies
        # along the trajectory, so the (1 + K_A/[L])^n term is a constant.
        ligand = self.driven("ligand", p.ligand)
        if ligand <= 0.0:
            response = np.zeros_like(tau)
        else:
            offset = (1.0 + p.kd / ligand) ** p.hill_n
            tau_n = tau**p.hill_n
            response = p.emax * tau_n / (offset + tau_n)
        return {
            f"{self.prefix}occupancy": np.full_like(np.asarray(surface, dtype=float), rho),
            f"{self.prefix}total": surface + internal,
            f"{self.prefix}transducer_ratio": np.asarray(tau, dtype=float),
            f"{self.prefix}response": np.asarray(response, dtype=float),
        }

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {
            f"{self.prefix}occupancy": "dimensionless",
            f"{self.prefix}total": self.unit,
            f"{self.prefix}transducer_ratio": "dimensionless",
            f"{self.prefix}response": "dimensionless",
        }

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            The four differential equations and the transducer coupling.
        """
        return [
            r"\frac{dR_s}{dt} = k_{syn}u + k_{rec}R_i - (k_{deg} + k_{int}\rho)R_s",
            r"\frac{dR_i}{dt} = k_{int}\rho R_s - (k_{rec} + k_{deg,i})R_i",
            r"\frac{du}{dt} = \frac{u_\infty(\rho) - u}{\tau_{up}}, \qquad "
            r"u_\infty(\rho) = \frac{K_{up} + \rho_{ref}}{K_{up} + \rho}",
            r"\frac{d\sigma}{dt} = \frac{\sigma_\infty(\rho) - \sigma}{\tau_{des}}, \qquad "
            r"\sigma_\infty(\rho) = 1 - d_{max}\frac{\rho^{h}}{K_{des}^{h} + \rho^{h}}",
            r"\tau_{\mathrm{eff}} = s\,\sigma\,\frac{R_s}{K_E}",
        ]
