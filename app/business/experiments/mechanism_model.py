"""Model variants for the mechanism ablation experiments."""
import json
from pathlib import Path

import torch

from model.model import BLADE as HistoricalBLADE
from .controls import MatchedPrefixEvidence, SemanticCapacityControl, reassign_time


CONTROLS = {'none', 'causal_time', 'semantic_capacity', 'base_relation', 'matched_prefix'}


class BLADE(HistoricalBLADE):
    def __init__(self, config):
        mode = config.get('mechanism_control', 'none')
        if mode not in CONTROLS:
            raise ValueError('Unknown mechanism control: ' + str(mode))
        if mode in {'causal_time', 'semantic_capacity'} and (
            not config.get('use_time') or config.get('time_module') != 'tcbim'
            or config.get('time_integration_stage') != 'early'
            or config.get('use_dynamic_behavior_intensity')):
            raise ValueError('E1 requires TCBIM-only at early and no relation extension')
        if mode == 'base_relation' and (config.get('use_time')
                or not config.get('use_dynamic_behavior_intensity')
                or not config.get('independent_behavior_relation')):
            raise ValueError('BaseRel requires endpoint construction profile, TCBIM off and independent base relation')
        if mode == 'matched_prefix' and (not config.get('use_time')
                or config.get('time_integration_stage') != 'early'
                or config.get('tdbia_evidence') != 'interval'
                or not config.get('use_dynamic_behavior_intensity')):
            raise ValueError('Matched-prefix requires the full interval reference profile')
        super().__init__(config)
        self.control_mode = mode
        self.mechanism_seed = int(config.get('mechanism_seed', 70000 + config['seed']))
        self.time_audit = dict(scope='all_forward_calls_including_repeated_training_views',
                               forward_calls=0, eligible_positions=0, changed_positions=0,
                               invalid_or_future_donors=0, mask_changes=0)
        self.control_definition = dict(
            mechanism_control=mode, mechanism_seed=self.mechanism_seed,
            global_rng_modified=False, historical_initialization_order_preserved=True,
            effective_joint_bias_enabled=self.dynamic_behavior_intensity is not None,
            independent_behavior_relation=bool(config.get('independent_behavior_relation', False)),
        )
        if mode == 'semantic_capacity':
            original = sum(p.numel() for p in self.tc_bim.parameters())
            self.tc_bim = SemanticCapacityControl(
                self.hidden_dims, original, config.get('tcbim_alpha', .1),
                config.get('tcbim_gate_bias', -2.), config.get('time_dropout', 0.),
                config.get('capacity_tolerance', .05), self.mechanism_seed,
                config.get('layer_norm_eps', 1e-12))
            self.control_definition['capacity'] = self.tc_bim.capacity
            self.control_definition['numeric_time_used'] = False
        elif mode == 'base_relation':
            # Build the same endpoint reference first; then remove only B.
            self.dynamic_behavior_intensity = None
            self.use_dynamic_behavior_intensity = False
            self.control_definition['effective_joint_bias_enabled'] = False
            self.control_definition['relation_formula'] = 'Sx + eta*Sz + mask'
        elif mode == 'matched_prefix':
            reference = self.dynamic_behavior_intensity.interval_evidence
            matched = MatchedPrefixEvidence(
                self.dynamic_behavior_intensity.bias_dim, self.num_heads,
                rank=config.get('interval_rank', 16), seed=self.mechanism_seed)
            matched.load_state_dict(reference.state_dict(), strict=True)
            self.dynamic_behavior_intensity.interval_evidence = matched
            self.control_definition['evidence_rule'] = 'count-matched visible prefix, excluding query and historical key'

    def forward(self, users, item_seqs, time_seqs, behaviors_seqs, target_behaviors):
        if self.control_mode == 'causal_time':
            changed, donors, enabled = reassign_time(users, item_seqs, time_seqs, self.mechanism_seed)
            positions = torch.arange(time_seqs.size(1), device=time_seqs.device)[None]
            self.time_audit['forward_calls'] += 1
            self.time_audit['eligible_positions'] += int(enabled.sum().item())
            self.time_audit['changed_positions'] += int((enabled & (changed != time_seqs)).sum().item())
            donor_valid = ((time_seqs >= 0) & (item_seqs > 0)).gather(1, donors)
            self.time_audit['invalid_or_future_donors'] += int((enabled & ((donors > positions) | ~donor_valid)).sum().item())
            self.time_audit['mask_changes'] += int(((changed >= 0) != (time_seqs >= 0)).sum().item())
            time_seqs = changed
        elif self.control_mode == 'matched_prefix':
            self.dynamic_behavior_intensity.interval_evidence.set_context(users, item_seqs)
        return super().forward(users, item_seqs, time_seqs, behaviors_seqs, target_behaviors)

    def export_control_diagnostics(self, directory):
        result = dict(definition=self.control_definition)
        if self.control_mode == 'causal_time':
            result['time_reassignment'] = self.time_audit
        if self.control_mode == 'matched_prefix':
            result['selection_audit'] = self.dynamic_behavior_intensity.interval_evidence.first_selection_audit
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / 'control_diagnostics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result
