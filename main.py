import argparse
import importlib
from utils import set_color, load_config_files, show_args_info, setup_global_seed, \
    check_output_path, data_partition, data_preparation
import torch
import json
from pathlib import Path

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value.")

def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]

def get_class_from_module(module_path, class_name):
    module = importlib.import_module(module_path)
    return getattr(module, class_name)
def main():

    parser = argparse.ArgumentParser()

    # main args
    parser.add_argument('--dataset', default='KuaiSAR', type=str)
    parser.add_argument('--config_files', type=str, default='./config/', help='config yaml files')
    parser.add_argument('--output_dir', type=str, help='checkpoint output directory')
    parser.add_argument('--run_dir', type=str, help='training log output directory')
    parser.add_argument('--experiment_tag', type=str, help='short checkpoint namespace for new experiments')
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument('--checkpoint_path', type=str, help='explicit checkpoint to load with --do_eval')
    parser.add_argument('--model', type=str, default='model.model',
                    help='Path to the model module to import')
    parser.add_argument('--trainer', type=str, default='trainer',
                    help='Trainer module path to import the trainer from')
    # model args

    parser.add_argument("--no", type=int, default=1, help="model/process idenfier, e.g., 1, 2, 3...")
    parser.add_argument("--dropout", type=float, help="hidden dropout p for embedding layer and FFN")
    parser.add_argument("--num_heads", type=int, help="num of attention heads")
    parser.add_argument("--num_experts", type=int, help="num of experts")
    parser.add_argument("--ffn_acti", type=str, help="activation function of FFN")

    parser.add_argument("--num_blocks", type=int, help="num of blocks")
    parser.add_argument("--hidden_dims", type=int, help="hidden dims")
    
    parser.add_argument("--early_fusion_type", type=str, help="early fusion")
    parser.add_argument("--transformer_num_heads", type=int, help="num of attention heads")
    parser.add_argument("--transformer_num_blocks", type=int, help="num of blocks")
    parser.add_argument("--transformer_dropout", type=float, help="dropout")
    parser.add_argument("--trade_off", type=float, help="trade off")

    # time module args
    parser.add_argument("--use_time", type=str2bool, nargs="?", const=True, help="use time-aware module")
    parser.add_argument("--max_time", type=float, help="max clipped time interval")
    parser.add_argument("--time_module", type=str, choices=["tsape", "tcbim"], help="time module")
    parser.add_argument("--time_fusion", type=str, choices=["add", "gate"], help="TSAPE fusion type")
    parser.add_argument("--time_model_type", type=str, help="time sequence type")
    parser.add_argument("--time_integration_stage", type=str, choices=["early", "mid", "both", "none"], help="time integration stage")
    parser.add_argument("--time_dropout", type=float, help="dropout for time modules")
    parser.add_argument("--time_bucket_boundaries", type=parse_float_list, help="comma-separated TC-BIM bucket boundaries")
    parser.add_argument("--tcbim_alpha", type=float, help="TC-BIM modulation amplitude")
    parser.add_argument("--tcbim_gate_bias", type=float, help="TC-BIM gate bias")
    parser.add_argument("--tcbim_context_encoder", type=str, choices=["mlp", "transformer"], help="TC-BIM context encoder")
    parser.add_argument("--tcbim_conditioning", choices=["full", "time_only", "constant_time"],
                        help="TFA conditioning ablation (default: full)")
    parser.add_argument('--mechanism_control', choices=['none', 'causal_time', 'semantic_capacity', 'base_relation', 'matched_prefix'])
    parser.add_argument('--mechanism_seed', type=int, help='seed for deterministic ablation sampling')
    parser.add_argument('--capacity_tolerance', type=float, help='active parameter matching tolerance for semantic control')

    # dynamic behavior intensity attention args
    parser.add_argument('--tdbia_evidence', choices=['off', 'interval'])
    parser.add_argument('--interval_rank', type=int)
    parser.add_argument('--independent_behavior_relation', type=str2bool, nargs='?', const=True, help='retain the behavior relation when joint bias is disabled')
    parser.add_argument("--use_dynamic_behavior_intensity", type=str2bool, nargs="?", const=True, help="use TD-BIA pairwise behavior-intensity attention bias")
    parser.add_argument("--dynamic_intensity_alpha_max", type=float, help="max absolute TD-BIA head-wise attention bias scale")
    parser.add_argument("--dynamic_intensity_alpha_init", type=float, help="initial TD-BIA head-wise attention bias scale")
    parser.add_argument("--dynamic_intensity_dropout", type=float, help="dropout for TD-BIA attention bias")
    parser.add_argument("--dynamic_intensity_temperature", type=float, help="temperature for TD-BIA pairwise intensity score")
    parser.add_argument("--dynamic_intensity_centering", type=str2bool, nargs="?", const=True, help="center TD-BIA scores over valid keys per query")
    parser.add_argument("--dynamic_intensity_dim", type=int, help="per-head projection dim for TD-BIA")
    parser.add_argument("--dynamic_intensity_use_behavior_similarity", type=str2bool, nargs="?", const=True, help="add behavior-similarity score when TD-BIA is enabled")
    parser.add_argument("--dynamic_behavior_similarity_alpha_max", type=float, help="max head-wise behavior-similarity attention scale for TD-BIA")
    parser.add_argument("--dynamic_behavior_similarity_alpha_init", type=float, help="initial behavior-similarity attention scale for TD-BIA")


    # train args
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of optimizer")
    parser.add_argument("--batch_size", type=int, default=1024, help="batch size of training phase")
    parser.add_argument("--seed", type=int, default=2023, help="global random seed for CUDA and pytorch")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--max_epochs", type=int, help="max epochs")
    parser.add_argument("--log_freq", type=int, help="log frequency")
    parser.add_argument("--eval_freq", type=int, help="evaluation frequency")
    parser.add_argument("--patience", type=int, help="early stopping patience")

    #loss args
    parser.add_argument("--contrast_type", type=str, default="Hybrid", help="contrast type")
    parser.add_argument("--rec_weight", type=float, default=1.0, help="rec weight")

    parser.add_argument("--cf_weight", type=float, default=0.1, help="cf weight")
    parser.add_argument("--temperature", type=float, default=0.01, help="temperature")

    #representation args
    parser.add_argument("--seq_representation_type", type=str, default="mean", help="seq representation type")
    parser.add_argument("--seq_representation_instancecl_type", type=str, default="concat", help="seq representation type")


    #augment_args
    parser.add_argument("--augment_type", type=str, default="Random", help="augmentation type")
    parser.add_argument("--click_prob", type=float, default=0.2, help="click probability")
    parser.add_argument("--mask_ratio", type=float, default=0.2, help="mask ratio")
    parser.add_argument("--time_prob", type=float, default=0.4, help="clip percentile")



    args = parser.parse_args()
    if args.checkpoint_path and not args.do_eval:
        parser.error('--checkpoint_path requires --do_eval')
    if args.checkpoint_path and not Path(args.checkpoint_path).is_file():
        parser.error('Checkpoint file does not exist: ' + args.checkpoint_path)

    TrainerClass = get_class_from_module(args.trainer, 'BLADETrainer')

    model_module = get_class_from_module(args.model, 'BLADE')

    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print(set_color('Using CUDA: ' + str(args.cuda_condition) + '\n', 'green'))

    config_dict = load_config_files(args.config_files, args)
    if config_dict.get('mechanism_control', 'none') != 'none' and args.model != 'app.business.experiments.mechanism_model':
        parser.error('Mechanism controls require --model app.business.experiments.mechanism_model')
    print('Attention implementation settings: ' + json.dumps({
        'tdbia_evidence': config_dict.get('tdbia_evidence', 'off'),
        'interval_rank': config_dict.get('interval_rank', 16),
        'independent_behavior_relation': config_dict.get('independent_behavior_relation', False),
        'joint_bias_enabled': config_dict.get('use_dynamic_behavior_intensity', False) and config_dict.get('mechanism_control') != 'base_relation',
    }, sort_keys=True))
    show_args_info(argparse.Namespace(**config_dict))

    setup_global_seed(config_dict['seed'])
    check_output_path(config_dict['output_dir'])

    data = data_partition(config_dict['dataset'])
    train_dataloader, valid_dataloader, test_dataloader, config_dict = data_preparation(config_dict, data)
    if config_dict.get('experiment_tag'):
        log_dir = Path(config_dict['run_dir'])
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / 'resolved_config.json').write_text(
            json.dumps(config_dict, indent=2, sort_keys=True, default=str), encoding='utf-8'
        )

    model = model_module(config=config_dict)
    if hasattr(model, 'control_definition'):
        print('Mechanism control definition: ' + json.dumps(model.control_definition, sort_keys=True), flush=True)
        if config_dict.get('run_dir'):
            Path(config_dict['run_dir']).mkdir(parents=True, exist_ok=True)
            (Path(config_dict['run_dir']) / 'control_definition.json').write_text(
                json.dumps(model.control_definition, indent=2), encoding='utf-8')
    print('Parameter inventory: ' + json.dumps(dict(
        total_parameters=sum(p.numel() for p in model.parameters()),
        interval_parameters=sum(p.numel() for name,p in model.named_parameters() if '.interval_evidence.' in name)
    )), flush=True)
    trainer = TrainerClass(model, train_dataloader, valid_dataloader, test_dataloader, config_dict)

    if config_dict['do_eval']:
        trainer.load()
        _, test_info = trainer.test()
        print(set_color(f'\nFinal Test Metrics: ' +
                        test_info + '\n', 'pink'))
    else:
        trainer.train()
    if hasattr(model, 'export_control_diagnostics'):
        model.export_control_diagnostics(config_dict['run_dir'])
    if config_dict.get('tdbia_evidence', 'off') != 'off':
        diagnostics = {key: float(value.cpu()) for key, value in
                       model.dynamic_behavior_intensity.interval_evidence.last_diagnostics.items()}
        diagnostics['scope'] = 'last_forward_batch_only_not_dataset_average'
        if config_dict.get('run_dir'):
            diagnostic_dir = Path(config_dict['run_dir'])
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            (diagnostic_dir / 'interval_diagnostics.json').write_text(
                json.dumps(diagnostics, indent=2), encoding='utf-8')
            evidence = model.dynamic_behavior_intensity.interval_evidence
            parameters = dict(readout=evidence.readout.detach().cpu().tolist())
            parameters['original_head_scales'] = (model.dynamic_behavior_intensity.alpha_max *
                model.dynamic_behavior_intensity.raw_head_scale.detach().tanh()).cpu().tolist()
            (diagnostic_dir / 'interval_parameters.json').write_text(
                json.dumps(parameters, indent=2), encoding='utf-8')
        print('TDBIA interval evidence diagnostics: ' + json.dumps(diagnostics), flush=True)
if __name__ == '__main__':
    main()
