r"""**The Virtual Layer** (`vl`) — Verifiable State-Space, Non-Linear Lift,
and Receiver-Governed Computational Runtime."""

from __future__ import annotations

from vl.accel import BRIDGE, NativeCoreBridge
from vl.authority import (
    AuthorityRefusedError,
    CasQuantumRegister,
    ContinuityStageSpec,
    Ed25519QuorumCluster,
    EffectLedger,
    GenesisContinuityRunner,
    PageSpace,
    ReceiverHypervisor,
)
from vl.canonical import (
    GENESIS_DIGEST,
    MAX_SAFE_INTEGER,
    CanonicalError,
    Ed25519Keypair,
    TemporalCoordinateV2,
    canonical_bytes,
    canonical_json,
    canonical_metadata_v1_digest,
    decode_binary64_hex,
    decode_canonical_metadata_v1,
    decode_temporal_int,
    domain_digest,
    ed25519_sign,
    ed25519_verify,
    encode_binary64_hex,
    encode_canonical_metadata_v1,
    encode_temporal_int,
    parse_strict_json,
    sha256_hex,
)
from vl.compiler import (
    AffinePrimitive,
    CandidateRealizer,
    CompilerRefusedError,
    IntentionCompiler,
    ObservationFormedProcessor,
    ProofProducingEGraph,
    RewriteRule,
    form_intention_quotient_processor,
)
from vl.continuous import (
    AutopoieticDiscoveryLoop,
    ContinuousVirtualSystem,
    HeadlessProcessDomain,
    dogfood_virtual_layer_workspace,
)
from vl.data_ground import (
    MAX_WINDOW,
    DataGroundEnvelope,
    DataGroundRefused,
    LensView,
    admit_byte_window,
    apply_lens,
    build_ipv4_datagram,
)
from vl.fabric import (
    BoundedIntentProjection,
    DataflowAddress,
    FabricTransportError,
    ReliableChannel,
    TerminalDataflowFabric,
    WorkloadDescriptor,
    project_bounded_intent,
)
from vl.ground import (
    CoordinateDomainError,
    CoordinateFrame,
    DualDerivationMismatchError,
    NavigationCostVector,
    SemanticAddress,
    StructuralMemory,
    VirtualGroundSpec,
    select_pareto_frontier,
)
from vl.law import (
    CertifiedLaw,
    HorizonExceededError,
    RealizedOrbitNavigator,
    certify_sequence_law,
    exhaustive_channel_capacity_certify,
    find_coordinate_int,
    find_coordinate_lcg,
    lcg_navigate_dual,
)
from vl.nonlinear import (
    BooleanKoopmanLift,
    FiniteFieldPolynomialLift,
    InvolutiveGate,
    NonlinearLiftRefused,
    ObservablePolynomialFlow,
    build_binary_increment_anf,
    compile_nonlinear_mlp_cut,
    compile_snc_relu_capsule,
    evaluate_nonlinear_mlp_cut,
    evaluate_snc_capsule_rational,
    jump_reversible_cubic_shear_u32,
    route_observable_with_representation_revision,
    run_involutive_circuit,
)
from vl.sheaf import CellularSheaf, SheafEdge, SheafResolution
from vl.signal import (
    SIGNAL8_GROUND,
    AmbiguousBranchError,
    AmbiguousObservationError,
    ExactRationalBackend,
    ModularRingBackend,
    Signal8Backend,
    SignalInstruction,
    SignalInterpreter,
    SignalProgram,
    verify_differential_backends,
    verify_signal8_exhaustive,
)
from vl.transit import (
    DelayLoopEngine,
    MailInstruction,
    OnlineFlashStreamState,
    QueueBackend,
    ReferenceMailBackend,
    TransitSubstrateError,
    VirtualMemoryMovementView,
)
from vl.triad import (
    AmbiguousGuardError,
    EpistemicAdmissionError,
    EpistemicStatus,
    K3,
    MooreMachine,
    QuotientRealization,
    erasure_entropy,
    minimize_moore_quotient,
)

__version__ = "0.1.0"
