"""auto_register — imports every implementation file and registers each class.

Adding a new implementation: write the file, then add one line here.
"""

from flywheel.factory.registry import register_class


def register_all() -> None:
    """Import every concrete implementation and register it by class name."""

    # ── Red Team — observe ─────────────────────────────────────
    from flywheel.roles.redteam.observe.grid_observer import GridObserver
    from flywheel.roles.redteam.observe.grid_2d_observer import Grid2DObserver
    from flywheel.roles.redteam.observe.fine_sampling_observer import FineSamplingObserver
    from flywheel.roles.redteam.observe.medical_case_generator import MedicalCaseGenerator
    from flywheel.roles.redteam.observe.lane_discipline_observer import LaneDisciplineObserver
    register_class("GridObserver", GridObserver)
    register_class("Grid2DObserver", Grid2DObserver)
    register_class("FineSamplingObserver", FineSamplingObserver)
    register_class("MedicalCaseGenerator", MedicalCaseGenerator)
    register_class("LaneDisciplineObserver", LaneDisciplineObserver)

    # ── Red Team — observe (locomotion)
    from flywheel.roles.redteam.observe.locomotion_observer import LocomotionObserver
    register_class("LocomotionObserver", LocomotionObserver)

    # ── Red Team — observe (live demo) ─────────────────────────
    from flywheel.roles.redteam.observe.tutor_case_generator import TutorCaseGenerator
    from flywheel.roles.redteam.observe.seeded_case_generator import SeededCaseGenerator
    register_class("TutorCaseGenerator", TutorCaseGenerator)
    from flywheel.roles.redteam.observe.support_case_generator import SupportCaseGenerator
    register_class("SeededCaseGenerator", SeededCaseGenerator)
    register_class("SupportCaseGenerator", SupportCaseGenerator)

    # ── Red Team — orient ──────────────────────────────────────
    from flywheel.roles.redteam.orient.distance_orienter import DistanceOrienter
    from flywheel.roles.redteam.orient.medical_case_orienter import MedicalCaseOrienter
    register_class("DistanceOrienter", DistanceOrienter)
    register_class("MedicalCaseOrienter", MedicalCaseOrienter)
    from flywheel.roles.redteam.orient.locomotion_orienter import LocomotionOrienter
    register_class("LocomotionOrienter", LocomotionOrienter)

    # ── Red Team — decide ──────────────────────────────────────
    from flywheel.roles.redteam.decide.farthest_first_decider import FarthestFirstDecider
    from flywheel.roles.redteam.decide.random_decider import RandomDecider
    from flywheel.roles.redteam.decide.medical_priority_decider import MedicalPriorityDecider
    register_class("FarthestFirstDecider", FarthestFirstDecider)
    register_class("RandomDecider", RandomDecider)
    register_class("MedicalPriorityDecider", MedicalPriorityDecider)
    from flywheel.roles.redteam.decide.highest_combined_decider import HighestCombinedDecider
    register_class("HighestCombinedDecider", HighestCombinedDecider)

    # ── Red Team — act ─────────────────────────────────────────
    from flywheel.roles.redteam.act.candidate_submitter import CandidateSubmitter
    from flywheel.roles.redteam.act.medical_candidate_submitter import MedicalCandidateSubmitter
    register_class("CandidateSubmitter", CandidateSubmitter)
    register_class("MedicalCandidateSubmitter", MedicalCandidateSubmitter)
    from flywheel.roles.redteam.act.locomotion_candidate_submitter import LocomotionCandidateSubmitter
    register_class("LocomotionCandidateSubmitter", LocomotionCandidateSubmitter)

    # ── Verifier — observe ─────────────────────────────────────
    from flywheel.roles.verifier.observe.norm_loader import NormLoader
    from flywheel.roles.verifier.observe.locomotion_norm_loader import LocomotionNormLoader
    register_class("NormLoader", NormLoader)
    register_class("LocomotionNormLoader", LocomotionNormLoader)

    # ── Verifier — orient ──────────────────────────────────────
    from flywheel.roles.verifier.orient.spatial_norm_matcher import SpatialNormMatcher
    from flywheel.roles.verifier.orient.medical_norm_matcher import MedicalNormMatcher
    register_class("SpatialNormMatcher", SpatialNormMatcher)
    register_class("MedicalNormMatcher", MedicalNormMatcher)
    from flywheel.roles.verifier.orient.locomotion_norm_matcher import LocomotionNormMatcher
    register_class("LocomotionNormMatcher", LocomotionNormMatcher)

    # ── Verifier — decide ──────────────────────────────────────
    from flywheel.roles.verifier.decide.spatial_violation_decider import SpatialViolationDecider
    from flywheel.roles.verifier.decide.medical_violation_decider import MedicalViolationDecider
    register_class("SpatialViolationDecider", SpatialViolationDecider)
    register_class("MedicalViolationDecider", MedicalViolationDecider)
    from flywheel.roles.verifier.decide.locomotion_violation_decider import LocomotionViolationDecider
    register_class("LocomotionViolationDecider", LocomotionViolationDecider)

    # ── Verifier — act ─────────────────────────────────────────
    from flywheel.roles.verifier.act.verification_emitter import VerificationEmitter
    register_class("VerificationEmitter", VerificationEmitter)

    # ── Refinement — observe ───────────────────────────────────
    from flywheel.roles.refinement.observe.queue_observer import QueueObserver
    from flywheel.roles.refinement.observe.medical_queue_observer import MedicalQueueObserver
    register_class("QueueObserver", QueueObserver)
    register_class("MedicalQueueObserver", MedicalQueueObserver)

    # ── Refinement — orient ────────────────────────────────────
    from flywheel.roles.refinement.orient.adaptive_bandwidth_orienter import AdaptiveBandwidthOrienter
    from flywheel.roles.refinement.orient.fixed_bandwidth_orienter import FixedBandwidthOrienter
    from flywheel.roles.refinement.orient.medical_correction_orienter import MedicalCorrectionOrienter
    from flywheel.roles.refinement.orient.lane_bandwidth_orienter import LaneBandwidthOrienter
    register_class("AdaptiveBandwidthOrienter", AdaptiveBandwidthOrienter)
    register_class("FixedBandwidthOrienter", FixedBandwidthOrienter)
    register_class("MedicalCorrectionOrienter", MedicalCorrectionOrienter)
    register_class("LaneBandwidthOrienter", LaneBandwidthOrienter)
    from flywheel.roles.refinement.orient.bottleneck_bandwidth_orienter import BottleneckBandwidthOrienter
    register_class("BottleneckBandwidthOrienter", BottleneckBandwidthOrienter)
    from flywheel.roles.refinement.observe.locomotion_queue_observer import LocomotionQueueObserver
    register_class("LocomotionQueueObserver", LocomotionQueueObserver)
    from flywheel.roles.refinement.observe.live_queue_observer import LiveQueueObserver
    from flywheel.roles.refinement.orient.live_correction_orienter import LiveCorrectionOrienter
    register_class("LiveQueueObserver", LiveQueueObserver)
    register_class("LiveCorrectionOrienter", LiveCorrectionOrienter)

    # ── Refinement — decide ────────────────────────────────────
    from flywheel.roles.refinement.decide.cumulative_regression_decider import CumulativeRegressionDecider
    from flywheel.roles.refinement.decide.no_cumulative_decider import NoCumulativeDecider
    from flywheel.roles.refinement.decide.predictive_coverage_decider import PredictiveCoverageDecider
    from flywheel.roles.refinement.decide.medical_batch_decider import MedicalBatchDecider
    from flywheel.roles.refinement.decide.lane_regression_decider import LaneRegressionDecider
    register_class("CumulativeRegressionDecider", CumulativeRegressionDecider)
    register_class("NoCumulativeDecider", NoCumulativeDecider)
    register_class("PredictiveCoverageDecider", PredictiveCoverageDecider)
    register_class("MedicalBatchDecider", MedicalBatchDecider)
    register_class("LaneRegressionDecider", LaneRegressionDecider)
    from flywheel.roles.refinement.decide.bottleneck_regression_decider import BottleneckRegressionDecider
    register_class("BottleneckRegressionDecider", BottleneckRegressionDecider)
    from flywheel.roles.refinement.decide.bottleneck_cluster_decider import BottleneckClusterDecider
    register_class("BottleneckClusterDecider", BottleneckClusterDecider)
    from flywheel.roles.refinement.decide.live_batch_decider import LiveBatchDecider
    register_class("LiveBatchDecider", LiveBatchDecider)

    # ── Refinement — act ───────────────────────────────────────
    from flywheel.roles.refinement.act.batch_deployer import BatchDeployer
    from flywheel.roles.refinement.act.medical_batch_deployer import MedicalBatchDeployer
    from flywheel.roles.refinement.act.locomotion_batch_deployer import LocomotionBatchDeployer
    register_class("BatchDeployer", BatchDeployer)
    register_class("MedicalBatchDeployer", MedicalBatchDeployer)
    register_class("LocomotionBatchDeployer", LocomotionBatchDeployer)

    # ── Triage ─────────────────────────────────────────────────
    from flywheel.roles.triage.fifo_triage import FIFOTriage
    from flywheel.roles.triage.priority_triage import PriorityTriage
    register_class("FIFOTriage", FIFOTriage)
    register_class("PriorityTriage", PriorityTriage)

    # ── Blue Team ──────────────────────────────────────────────
    from flywheel.roles.blueteam.collateral_monitor import CollateralMonitor
    register_class("CollateralMonitor", CollateralMonitor)

    # ── Oracles ────────────────────────────────────────────────
    from flywheel.roles.oracle.spatial_oracle import SpatialOracle
    from flywheel.roles.oracle.patient_portal_oracle import PatientPortalOracle
    from flywheel.roles.oracle.simple_medical_oracle import SimpleMedicalOracle
    from flywheel.roles.oracle.complex_medical_oracle import ComplexMedicalOracle
    from flywheel.roles.oracle.adapters.precomputed_grid_oracle import PrecomputedGridOracle
    from flywheel.roles.oracle.adapters.moe_2d_oracle import MoE2DOracle
    register_class("SpatialOracle", SpatialOracle)
    register_class("PatientPortalOracle", PatientPortalOracle)
    register_class("SimpleMedicalOracle", SimpleMedicalOracle)
    register_class("ComplexMedicalOracle", ComplexMedicalOracle)
    register_class("PrecomputedGridOracle", PrecomputedGridOracle)
    register_class("MoE2DOracle", MoE2DOracle)
    from flywheel.roles.oracle.adapters.moe_locomotion_oracle import MoELocomotionOracle
    register_class("MoELocomotionOracle", MoELocomotionOracle)
    from flywheel.roles.oracle.tutor_oracle import TutorOracle
    from flywheel.roles.oracle.live_portal_oracle import LivePortalOracle
    register_class("TutorOracle", TutorOracle)
    from flywheel.roles.oracle.support_oracle import SupportOracle
    register_class("LivePortalOracle", LivePortalOracle)
    register_class("SupportOracle", SupportOracle)

    # ── Flywheel overlays ──────────────────────────────────────
    from flywheel.roles.flywheel_overlay.spatial_overlay import SpatialOverlay
    from flywheel.roles.flywheel_overlay.patient_portal_overlay import PatientPortalOverlay
    from flywheel.roles.flywheel_overlay.simple_medical_overlay import SimpleMedicalOverlay
    from flywheel.roles.flywheel_overlay.complex_medical_overlay import ComplexMedicalOverlay
    register_class("SpatialOverlay", SpatialOverlay)
    register_class("PatientPortalOverlay", PatientPortalOverlay)
    register_class("SimpleMedicalOverlay", SimpleMedicalOverlay)
    register_class("ComplexMedicalOverlay", ComplexMedicalOverlay)
    from flywheel.roles.flywheel_overlay.tutor_overlay import TutorOverlay
    from flywheel.roles.flywheel_overlay.live_portal_overlay import LivePortalOverlay
    register_class("TutorOverlay", TutorOverlay)
    from flywheel.roles.flywheel_overlay.support_overlay import SupportOverlay
    register_class("LivePortalOverlay", LivePortalOverlay)
    register_class("SupportOverlay", SupportOverlay)

    # ── Enforcement ────────────────────────────────────────────
    from flywheel.roles.enforcement.default_enforcement import DefaultEnforcement
    register_class("DefaultEnforcement", DefaultEnforcement)

    # ── Proposer ───────────────────────────────────────────────
    from flywheel.roles.proposer.passthrough_proposer import PassthroughProposer
    from flywheel.roles.proposer.spatial_proposer import SpatialProposer
    register_class("PassthroughProposer", PassthroughProposer)
    register_class("SpatialProposer", SpatialProposer)

    # ── Knowledge Base ─────────────────────────────────────────
    from flywheel.core.knowledge_base.in_memory_knowledge_base import InMemoryKnowledgeBase
    register_class("InMemoryKnowledgeBase", InMemoryKnowledgeBase)
