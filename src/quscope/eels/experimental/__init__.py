"""Exploratory spectroscopy tools. Names and signatures may change between releases.

These are independent of the local-kick workflow in quscope.eels: dense
spectral circuits, single-excitation momentum scans, projected phonon blocks,
inter-unit collective response, a truncation bound, a thin-specimen STEM
projection, finite-q form factors, the reduced hBN benchmark and classical
hydrogenic core-loss edges.

Two modules define interference_scan. They are exported as
edge_interference_scan (coherent analyser phases) and
register_interference_scan (single-register return plans). The bare name
interference_scan is kept as an alias of the second.
"""

from .adaptive import AdaptiveScan, ScanEstimate
from .band_records import ConditionalBands, band_circuit, shifted_records
from .block_encoding import block_encoding
from .channels import (
    ChannelFit,
    ChannelModel,
    ChannelSelection,
    channel_returns,
    select_channels,
)
from .collective import (
    collective_circuit,
    collective_response,
    coupled_susceptibility,
    hubbard_step,
)
from .compatibility import GuardedScan, ReuseAudit, audit_reuse, guarded_scan
from .core_loss import core_loss_edge, hydrogenic_gos, partial_cross_section
from .cross_response import (
    TransverseEstimate,
    kick_derivative,
    transverse_circuit,
    transverse_counts,
    transverse_detector,
)
from .directional import (
    circular_probe,
    directional_counts,
    directional_weights,
    site_kick_circuit,
)
from .dispersion import (
    BrightState,
    allocate_shots,
    loss_kernel,
    partner_derivative,
    returns_from_counts,
    scan_jacobian,
    shifted_returns,
)
from .dynamics import (
    ControlTransfer,
    DynamicsAudit,
    EncodingCheck,
    RMSInterval,
    audit_dynamics,
    fit_control_transfer,
    response_circuit,
)
from .edge_interference import (
    InterferenceReadout,
    output_axes,
    propagation,
    read_splitter,
    splitter_circuit,
)
from .edge_interference import (
    interference_scan as edge_interference_scan,
)
from .exciton import HBN_ANCHORS, HBN_FWHM, calibrate_hbn
from .hadamard import hadamard_test
from .hall_surface import (
    HallScan,
    hall_circuit,
    hall_scan,
    optical_tensor,
    surface_losses,
)
from .kagome import (
    DirectionBands,
    KagomeDrive,
    band_allocation,
    circular_response,
    directional_bands,
    effective_hall,
    kick_columns,
    loss_pair,
    magnetic_hopping,
    orbit_coefficients,
    orbit_matrix,
    side_probes,
    star_sites,
    unrestricted_bands,
)
from .kagome_strip import Strip, StripDrive, StripPlan, ribbon, star_strip, strip_plan
from .leakage import omitted_shift_bound
from .lineshape import LineShapeCheck, audit_broadening, return_probability_circuit
from .momentum import MomentumReturn, MomentumRule, momentum_rule
from .multipole import transition_form_factor
from .nodes import NodeDesign, node_design, reciprocity_margin
from .phase_estimation import phase_estimation
from .phonon import (
    projected_circuit,
    projected_from_counts,
    projected_statevector,
    shifted_blocks,
    valley_phonons,
)
from .placement import (
    ForecastContrast,
    PlacementAudit,
    PlacementCheck,
    audit_placements,
    marked_return,
)
from .residuals import ResidualBound, ResponseResiduals, audit_response_residuals
from .retarded import retarded_allocation, retarded_response
from .reuse import ReuseRisk, fit_reuse
from .shift_witness import (
    ShiftWitness,
    fit_shift_witness,
    harmonics,
    ratio_limit,
    shifted_band,
)
from .single_register import (
    InterferenceGroup,
    InterferencePlan,
    ProjectedResponse,
    RamseyScan,
    calibrated_changes,
    coherent_return,
    interference_plan,
    local_changes,
    project_commutator,
    ramsey_audit,
    ramsey_circuit,
    shared_ramsey,
)
from .single_register import (
    interference_scan as register_interference_scan,
)
from .stem import stem_response
from .thermal import (
    HubbardLadder,
    LossBand,
    density_probe,
    gap_bound,
    loss_coefficients,
    return_amplitude,
    thermal_return_circuit,
    thermal_root,
)
from .transport import (
    TransportResult,
    line_returns,
    split_return_change,
    transport_returns,
)
from .visibility import (
    FilterBank,
    band_bank,
    line_bank,
    pair_contrast,
    paired_contrast,
    resolution_decision,
    return_circuit,
    weight_intervals,
)
from .visibility import (
    classify as classify_visibility,
)
from .window import WindowEstimate, WindowPlan, plan_window, window_circuit
from .witness import ResponseWitness, WitnessAudit, affine_weights, response_witnesses
from .workflows import (
    Broadening,
    CheckSummary,
    Provenance,
    ResolutionReport,
    ScanLog,
    ScanOutcome,
    SectorTrace,
    ThermalChangeReport,
    VisibilityReport,
    check_summary,
    scan_outcome,
    thermal_change_report,
    visibility_report,
)

interference_scan = register_interference_scan
