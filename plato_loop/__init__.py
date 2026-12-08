"""plato_loop: Using Plato's Key to Train, Fold, and Steer Looped Transformers on a Single GPU.

Modules:
  - keys: Closed-form Lexical & Executive Workspace Procrustes Keys + Euclidean Bisector Calibration
  - traits: Zero-Token Transferable Model Quality Cartridges (.key) across architectures
  - spacetime_distill:
      1) SpaceTimeLoopUpgrader (Tool 2: Supervising silent loops in looped transformers via R*_{l(r)})
      2) NormalToLoopedFolder (Tool 1: Folding any standard LLM's middle layers into a recurrent block)
"""

from .blackbox_profiler import (
    ECCS_CANONICAL_AXES_8,
    PANGRAM_ECCS_FEATURE_NAMES_32,
    ROSETTA_BATTERY_40,
    ROSETTA_BATTERY_SPECS_40,
    ROSETTA_SUBBATTERIES_8,
    BlackBoxRosettaEstimator,
    extract_pangram_eccs_observables,
    profile_api_model,
)
from .drift_watch import (
    DriftWatchLedger,
    FrontierSnapshot,
    compute_checkpoint_drift,
    detect_teacher_distillation_cluster,
)
from .eccs_atlas import UniversalECCSAtlas
from .skill_router import (
    CANONICAL_SKILL_LIBRARY_SPECS,
    ComposableSkillRouter,
    SkillCartridgeEntry,
    estimate_query_eccs_demand_8d,
    lowdin_orthogonalize_columns,
)
from .keys import PlatonicKey, bisector_critical_scale, fit_procrustes_key
from .portable import (
    BehaviorPatchHandle,
    LayerTraitSlice,
    PortableBehaviorModule,
    attach_portable_behaviors,
    compose_compiled_behaviors,
    depth_frac_to_layer_idx,
    get_decoder_layers,
)
from .spacetime_distill import (
    FoldedRecurrentCore,
    LoRALinear,
    TokenSelectiveGate,
    fold_standard_llm_layers,
    spacetime_alignment_loss,
)
from .spectrometer import (
    LineageComparisonVerdict,
    SpectrometerProfile,
    analyze_saved_spectrometer_json,
    classify_xy_lineage,
    compare_lineage_pair,
    compute_spectrometer_profile_from_activations,
    profile_hf_causal_lm,
)
from .traits import TraitCartridge
from .translator_bus import (
    ServingEconomicsReport,
    ZeroPassPlatoBus,
    apply_rms_norm_rows,
    compute_serving_economics,
)
from .weight_clubhouse import (
    ClubhouseRack,
    EmployeeWeightProfile,
    LoRAPullRequest,
    WeightGitRepository,
    ZeroPassLoRAScanner,
    decompile_lora_to_eccs,
    merge_pull_requests_lowdin,
    scan_lora_safetensors,
)
from .weight_crispr import (
    CompiledLoRALayer,
    DrugPrescription,
    compile_prescription_to_lora_layers,
    compute_pharmacology_atlas,
    export_peft_lora_adapter,
    fold_lora_permanently_into_linear_weights,
    solve_associative_mlp_gate,
)
from .pocket_giants import (
    MicroSWESandbox,
    MicroSWETask,
    Sub2BBackboneAdapter,
    ZCadSpec,
    apply_shared_weight_microloop,
    build_agentic_bpb_held_out_traces,
    build_disjoint_3d_hardware_benchmarks,
    build_disjoint_swe_benchmarks,
    compute_agentic_bpb_batch,
    export_zcad_spec_to_ascii_stl,
    grade_3d_scenes_batch_webgl,
    held_out_axis_stiefel_transfer,
    relational_rsa_zero_param,
)
from .coordinate_rl import (
    DarkPeriodicTableEntry,
    DarkPeriodicTableResult,
    GRPORolloutBatch,
    HighPowerDarkSpectroscope,
    MountedCoordinateOrganHandle,
    MultiSpeciesECCSGRPOTrainer,
    SpeciesOperationalChart,
    SubstrateFreeCoordinatePolicy,
    attach_dynamic_coordinate_organ,
    build_species_operational_chart,
    run_synthetic_coordinate_rl_demo,
)

__all__ = [
    "UniversalECCSAtlas",
    "PlatonicKey",
    "TraitCartridge",
    "PortableBehaviorModule",
    "LayerTraitSlice",
    "BehaviorPatchHandle",
    "attach_portable_behaviors",
    "compose_compiled_behaviors",
    "depth_frac_to_layer_idx",
    "get_decoder_layers",
    "LoRALinear",
    "TokenSelectiveGate",
    "FoldedRecurrentCore",
    "bisector_critical_scale",
    "fit_procrustes_key",
    "fold_standard_llm_layers",
    "spacetime_alignment_loss",
    "DrugPrescription",
    "CompiledLoRALayer",
    "solve_associative_mlp_gate",
    "compile_prescription_to_lora_layers",
    "export_peft_lora_adapter",
    "fold_lora_permanently_into_linear_weights",
    "compute_pharmacology_atlas",
    "ZeroPassPlatoBus",
    "ServingEconomicsReport",
    "compute_serving_economics",
    "apply_rms_norm_rows",
    "SpectrometerProfile",
    "LineageComparisonVerdict",
    "classify_xy_lineage",
    "compute_spectrometer_profile_from_activations",
    "compare_lineage_pair",
    "analyze_saved_spectrometer_json",
    "profile_hf_causal_lm",
    "ECCS_CANONICAL_AXES_8",
    "PANGRAM_ECCS_FEATURE_NAMES_32",
    "ROSETTA_BATTERY_40",
    "ROSETTA_BATTERY_SPECS_40",
    "ROSETTA_SUBBATTERIES_8",
    "BlackBoxRosettaEstimator",
    "extract_pangram_eccs_observables",
    "profile_api_model",
    "FrontierSnapshot",
    "DriftWatchLedger",
    "compute_checkpoint_drift",
    "detect_teacher_distillation_cluster",
    "CANONICAL_SKILL_LIBRARY_SPECS",
    "SkillCartridgeEntry",
    "ComposableSkillRouter",
    "estimate_query_eccs_demand_8d",
    "lowdin_orthogonalize_columns",
    "DarkPeriodicTableEntry",
    "DarkPeriodicTableResult",
    "HighPowerDarkSpectroscope",
    "SpeciesOperationalChart",
    "build_species_operational_chart",
    "SubstrateFreeCoordinatePolicy",
    "GRPORolloutBatch",
    "MultiSpeciesECCSGRPOTrainer",
    "MountedCoordinateOrganHandle",
    "attach_dynamic_coordinate_organ",
    "run_synthetic_coordinate_rl_demo",
]
