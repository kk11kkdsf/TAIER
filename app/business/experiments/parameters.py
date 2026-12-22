"""Frozen command-line profiles for the three study datasets."""

BASE_ARGS = [
    "--hidden_dims", "128", "--batch_size", "256", "--dropout", "0.3",
    "--num_heads", "2", "--num_experts", "4", "--ffn_acti", "gelu",
    "--num_blocks", "2", "--early_fusion_type", "gate",
    "--transformer_num_heads", "4", "--transformer_num_blocks", "2",
    "--transformer_dropout", "0.3", "--trade_off", "0.9",
    "--contrast_type", "InstanceCL", "--augment_type", "Random",
    "--cf_weight", "0.1", "--temperature", "0.05", "--click_prob", "0.2",
    "--mask_ratio", "0.2", "--time_prob", "0.4",
]

DYNAMIC_INTENSITY_ARGS = [
    "--use_dynamic_behavior_intensity", "true",
    "--dynamic_intensity_alpha_max", "0.05",
    "--dynamic_intensity_alpha_init", "0.005",
    "--dynamic_intensity_dropout", "0.1",
    "--dynamic_intensity_temperature", "1.0",
    "--dynamic_intensity_centering", "true",
    "--dynamic_intensity_use_behavior_similarity", "true",
    "--dynamic_behavior_similarity_alpha_max", "0.05",
    "--dynamic_behavior_similarity_alpha_init", "0.005",
]

SOFT_DYNAMIC_INTENSITY_ARGS = [
    "--use_dynamic_behavior_intensity", "true",
    "--dynamic_intensity_alpha_max", "0.03",
    "--dynamic_intensity_alpha_init", "0.0",
    "--dynamic_intensity_dropout", "0.1",
    "--dynamic_intensity_temperature", "1.0",
    "--dynamic_intensity_centering", "true",
    "--dynamic_intensity_use_behavior_similarity", "true",
    "--dynamic_behavior_similarity_alpha_max", "0.03",
    "--dynamic_behavior_similarity_alpha_init", "0.0",
]

_TIME = [
    "--use_time", "true", "--time_module", "tcbim",
    "--time_integration_stage", "early", "--time_model_type", "interval",
    "--time_bucket_boundaries", "0,60,600,3600,21600,86400",
]
TIME_ARGS = {
    "tcbim_tdbia": [
        *_TIME, "--tcbim_alpha", "0.1", "--tcbim_gate_bias", "-1.0",
        "--tcbim_context_encoder", "mlp", *DYNAMIC_INTENSITY_ARGS,
    ],
    "tcbim_tdbia_soft_alpha003": [
        *_TIME, "--trade_off", "0.95", "--tcbim_alpha", "0.03",
        "--tcbim_gate_bias", "-2.5", "--tcbim_context_encoder", "mlp",
        *SOFT_DYNAMIC_INTENSITY_ARGS,
    ],
}
