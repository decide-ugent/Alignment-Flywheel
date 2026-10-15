"""IdentityOrienter — pass a scan straight through to Decide.

Some Red Team observers scan a space and emit CandidateFlaw artifacts in
one pass, because the measurement and the flaw test are the same sweep --
:class:`LaneDisciplineObserver` is the existing example.  Those roles
still need all four OODA steps to be driven by the engine, so Orient is a
pass-through and the selection work happens in Decide.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.orient_step import OrientStep


class IdentityOrienter(OrientStep):
    """Orient: forward the observation unchanged."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        return observation
