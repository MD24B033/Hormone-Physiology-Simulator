"""Coupled feedback axes.

Three axes are modelled, each as a closed loop with explicit negative feedback:

* :mod:`~hpa.models.axes.thyroid` -- hypothalamic-pituitary-thyroid, TRH to TSH to T4/T3;
* :mod:`~hpa.models.axes.adrenal` -- hypothalamic-pituitary-adrenal, CRH to ACTH to
  cortisol, with an optional circadian drive;
* :mod:`~hpa.models.axes.glucose` -- glucose, insulin and glucagon, in the style of the
  Bergman minimal model.

The adrenal axis is abbreviated HPA in the literature, which collides with this package's
name; the module is therefore called ``adrenal``.
"""

from hpa.models.axes.adrenal import AdrenalAxis, AdrenalAxisParams
from hpa.models.axes.glucose import GlucoseAxis, GlucoseAxisParams
from hpa.models.axes.thyroid import ThyroidAxis, ThyroidAxisParams

#: Registry of axis models by configuration key, used by :mod:`hpa.core.registry`.
AXIS_MODELS = {
    "thyroid": ThyroidAxis,
    "adrenal": AdrenalAxis,
    "glucose": GlucoseAxis,
}

__all__ = [
    "AXIS_MODELS",
    "AdrenalAxis",
    "AdrenalAxisParams",
    "GlucoseAxis",
    "GlucoseAxisParams",
    "ThyroidAxis",
    "ThyroidAxisParams",
]
