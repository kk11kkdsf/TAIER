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

JOINT_BIAS_ARGS = [
    "--use_joint_bias", "true",
    "--joint_bias_max", "0.05",
    "--joint_bias_init", "0.005",
    "--joint_bias_dropout", "0.1",
    "--joint_bias_temperature", "1.0",
    "--joint_bias_centering", "true",
    "--use_behavior_relation", "true",
    "--behavior_relation_max", "0.05",
    "--behavior_relation_init", "0.005",
]

LOW_AMPLITUDE_BIAS_ARGS = [
    "--use_joint_bias", "true",
    "--joint_bias_max", "0.03",
    "--joint_bias_init", "0.0",
    "--joint_bias_dropout", "0.1",
    "--joint_bias_temperature", "1.0",
    "--joint_bias_centering", "true",
    "--use_behavior_relation", "true",
    "--behavior_relation_max", "0.03",
    "--behavior_relation_init", "0.0",
]

_TIME = [
    "--use_time", "true", "--time_module", "tfa",
    "--time_integration_stage", "early", "--time_model_type", "interval",
    "--time_bucket_boundaries", "0,60,600,3600,21600,86400",
]
TIME_ARGS = {
    "standard": [
        *_TIME, "--tfa_alpha", "0.1", "--tfa_gate_bias", "-1.0",
        "--tfa_context_encoder", "mlp", *JOINT_BIAS_ARGS,
    ],
    "low_amplitude": [
        *_TIME, "--trade_off", "0.95", "--tfa_alpha", "0.03",
        "--tfa_gate_bias", "-2.5", "--tfa_context_encoder", "mlp",
        *LOW_AMPLITUDE_BIAS_ARGS,
    ],
}
