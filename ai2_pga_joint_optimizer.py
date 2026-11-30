"""Load the unified PGA optimizer regardless of legacy module cache/path order."""
from pathlib import Path
import importlib.util
import sys
import inspect

_name = "_ai2_unified_portfolio_optimizer"
_path = Path(__file__).resolve().with_name("portfolio_optimizer.py")
_spec = importlib.util.spec_from_file_location(_name, _path)
if _spec is None or _spec.loader is None:
    raise ImportError("Unified PGA joint optimizer unavailable.")
_module = importlib.util.module_from_spec(_spec)
# Dataclasses resolve annotations via the defining module in sys.modules.
sys.modules[_name] = _module
try:
    _spec.loader.exec_module(_module)
except Exception:
    sys.modules.pop(_name, None)
    raise
PortfolioSettings = _module.PortfolioSettings
optimize_portfolio = _module.optimize_portfolio
if not {"scenario_scores", "scenario_cuts"} <= set(inspect.signature(optimize_portfolio).parameters):
    raise ImportError("Unified PGA optimizer lacks joint-scenario support.")
