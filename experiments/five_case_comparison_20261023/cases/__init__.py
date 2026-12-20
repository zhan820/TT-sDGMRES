"""Five independently configurable, core-only TT test problems."""
from . import neumann, coupled_diffusion, convection_diffusion, markov, jordan

CASES = {
    "neumann": neumann,
    "coupled_diffusion": coupled_diffusion,
    "convection_diffusion": convection_diffusion,
    "markov": markov,
    "jordan": jordan,
}


def get_defaults(name):
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; choose one of {list(CASES)}")
    return dict(CASES[name].DEFAULTS)


def build_case(name, overrides=None):
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; choose one of {list(CASES)}")
    return CASES[name].build(**(overrides or {}))


def get_solver_overrides(name):
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; choose one of {list(CASES)}")
    return dict(CASES[name].SOLVER_OVERRIDES)
