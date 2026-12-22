import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import math
import os
import hashlib
import json
from module import *
from model.interval_evidence import IntervalRelationEvidence
from time_utils import (
    DynamicBehaviorIntensityBias,
    TimeAwareFusion,
    TemporalBehaviorIntentModulator,
)
    
class BasicModel(nn.Module):
    '''
    put some public attributes and methods here...
    '''
    def __init__(self, config):
        super(BasicModel, self).__init__()

        self.config = config
        self.user_num = config['user_num']
        self.item_num = config['item_num']
        self.behavior_types = config['behavior_types']
        self.cuda_condition = config['cuda_condition']
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.maxlen = config['maxlen']
        self.hidden_dims = config['hidden_dims']
        self.dropout_rate = config['dropout']
        self.init_std = config['init_std']
        
        self.hidden_dims = config['hidden_dims']
        self.dropout_rate = config['dropout']
        self.init_std = config['init_std']
        self.num_experts = config['num_experts']
        self.save_path = config['output_dir']
        self.num_blocks = config['num_blocks']
        self.num_heads = config['num_heads']
        self.no = config['no']
        self.use_mutl_gate=False
        self.save_path = config['output_dir']
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        self.no = config['no']
        self.model_name = str(self.__class__.__name__)
        intensity_tag = ""
        if config.get('use_dynamic_behavior_intensity', False):
            intensity_tag = (
                f"tdbia=True."
                f"da={config.get('dynamic_intensity_alpha_max', 0.05)}."
                f"di={config.get('dynamic_intensity_alpha_init', 0.0)}."
                f"dc={config.get('dynamic_intensity_centering', True)}."
            )
        fname = f"{self.model_name}_model.dataset={config['dataset']}." \
                f"hs={config['num_heads']}.es={config['num_experts']}.nb={config['num_blocks']}." \
                f"hd={config['hidden_dims']}.d={config['dropout']}.ml={config['maxlen']}." \
                f"rw={config['rec_weight']}.cw={config['cf_weight']}." \
                f"to={config['trade_off']}." \
                f"ut={config.get('use_time', True)}.tm={config.get('time_module', 'tsape')}." \
                f"tf={config.get('time_fusion', 'none')}." \
                f"ts={config.get('time_integration_stage', 'early')}." \
                f"{intensity_tag}" \
                f"at={config['augment_type']}." \
                f"ep={config['max_epochs']}.st={config['seed']}.lr={config['lr']}." \
                f"no={self.no}.pth"
        if config.get('experiment_tag'):
            # Keep paths short; evaluation/location must not change weight identity.
            operational_keys = {'do_eval', 'checkpoint_path', 'config_files', 'output_dir',
                                'run_dir', 'cuda_condition', 'no'}
            identity_config = {key: value for key, value in config.items() if key not in operational_keys}
            encoded = json.dumps(identity_config, sort_keys=True, default=str).encode('utf-8')
            config_hash = hashlib.sha256(encoded).hexdigest()[:12]
            tag = config['experiment_tag']
            if not tag or len(tag) > 40 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in tag):
                raise ValueError('experiment_tag must contain 1-40 ASCII letters, digits, _ or -')
            fname = f'{tag}.seed{config["seed"]}.{config_hash}.pth'
        self.save_path = os.path.join(self.save_path, fname)
        if config.get('checkpoint_path'):
            if not config.get('do_eval', False):
                raise ValueError('checkpoint_path is only supported with do_eval; it never overwrites training weights')
            self.save_path = os.fspath(config['checkpoint_path'])
        if isinstance(config['ffn_acti'], str):
            self.FFN_acti_fn = ACTIVATION_FUNCTION[config['ffn_acti']]
        else:
            self.FFN_acti_fn = config['ffn_acti']
    def init_weights(self, module):
        """
        Initialize the weights
        """
        if isinstance(module, nn.Embedding):
            nn.init.xavier_normal_(module.weight.data)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        else:
            pass
class GatedFusion(nn.Module):
    def __init__(self, input_dim):
        super(GatedFusion, self).__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, 2) 
        )

    def forward(self, a, b):
        concat = torch.cat([a, b], dim=-1)
        scores = self.projection(concat) 
        weights = F.softmax(scores, dim=-1)
        feat1_weighted = a * weights[..., 0].unsqueeze(-1)  # [B, L, D]
        feat2_weighted = b * weights[..., 1].unsqueeze(-1)  # [B, L, D]
        output = feat1_weighted + feat2_weighted
        #output=
        return output
class GatedFusion1(nn.Module):
    def __init__(self, input_dim):
        super(GatedFusion1, self).__init__()
        self.gate_layer = nn.Linear(2 * input_dim, input_dim)

    def forward(self, a, b):
        concat = torch.cat([a, b], dim=-1)
        gate = torch.sigmoid(self.gate_layer(concat))
        output = gate * a + (1 - gate) * b
        #output=
        return output
class EarlyModel(nn.Module):
    def __init__(self,config):
        super(EarlyModel, self).__init__()
        self.fusion_type = config['early_fusion_type']
        self.hidden_dims = config['hidden_dims']
        if self.fusion_type == 'concat':
            self.fusion_layer = MLP(config)
        elif self.fusion_type == 'gate':
            self.fusion_layer = GatedFusion(self.hidden_dims)
        self.transformer = Transformer_early(config)
        self.LayerNorm = nn.LayerNorm(self.hidden_dims, eps=config.get('layer_norm_eps', 1e-12))
        self.emb_dropout=nn.Dropout(p=config['dropout'])
    def forward(self,u,item_emb,bs_emb,pos_emb,tbs_emb,attn_mask,
                time_seq=None,time_fusion=None,time_model_type='interval'):
        if self.fusion_type == 'concat':
            hidden_states = torch.cat((item_emb,bs_emb),dim=-1)
            hidden_states=self.fusion_layer(hidden_states)
        elif self.fusion_type == 'gate':
            hidden_states=self.fusion_layer(item_emb,bs_emb)
        else:
            hidden_states=item_emb+bs_emb
        hidden_states=hidden_states+pos_emb
        hidden_states=self.LayerNorm(hidden_states)
        hidden_states=self.emb_dropout(hidden_states)
        if time_fusion is not None and time_seq is not None and torch.any(time_seq >= 0):
            hidden_states=time_fusion(
                hidden_states,
                time_seq.float(),
                model_type=time_model_type,
            )
        hidden_states=self.transformer(hidden_states,attn_mask)
        return hidden_states
    
class BLADE(BasicModel):
    def __init__(self,config):
        super(BLADE, self).__init__(config=config)
        self.trade_off = config['trade_off']
        # Add behavior prediction head
        self.emb_layernorm = nn.LayerNorm(self.hidden_dims, eps=config.get('layer_norm_eps', 1e-12))
        # embedding
        self.item_emb = nn.Embedding(self.item_num+1, self.hidden_dims, padding_idx=0)
        self.pos_emb = nn.Embedding(self.maxlen, self.hidden_dims,padding_idx=0)
        #self.pos_emb = nn.Embedding(self.maxlen, self.hidden_dims)
        self.behavior_emb=nn.Embedding(self.behavior_types+1, self.hidden_dims, padding_idx=0)
        self.user_factors=nn.Embedding(self.user_num+1, self.behavior_types, padding_idx=0)
        self.emb_dropout = nn.Dropout(p=self.dropout_rate)
        self.use_time = config.get('use_time', True)
        self.time_module = config.get('time_module', 'tsape').lower()
        if self.time_module not in {'tsape', 'tcbim'}:
            raise ValueError("time_module must be one of: tsape, tcbim")
        self.time_model_type = config.get('time_model_type', 'interval')
        self.time_integration_stage = config.get('time_integration_stage', 'early').lower()
        if self.time_integration_stage not in {'early', 'mid', 'both', 'none'}:
            raise ValueError("time_integration_stage must be one of: early, mid, both, none")
        time_fusion_kwargs = dict(
            hidden_size=self.hidden_dims,
            max_time=config.get('max_time', config.get('time_max', 3000.0)),
            layer_norm_eps=config.get('layer_norm_eps', 1e-12),
            initializer_range=config.get('initializer_range', self.init_std),
            dropout_prob=config.get('time_dropout', 0.0),
            fusion=config.get('time_fusion', 'add'),
        )
        self.time_fusion_early = TimeAwareFusion(**time_fusion_kwargs)
        self.time_fusion_mid = TimeAwareFusion(**time_fusion_kwargs)
        self.tc_bim = TemporalBehaviorIntentModulator(
            hidden_size=self.hidden_dims,
            max_time=config.get('max_time', config.get('time_max', 3000.0)),
            boundaries=config.get('time_bucket_boundaries', [0, 60, 600, 3600, 21600, 86400]),
            alpha=config.get('tcbim_alpha', 0.1),
            gate_bias=config.get('tcbim_gate_bias', -2.0),
            layer_norm_eps=config.get('layer_norm_eps', 1e-12),
            dropout_prob=config.get('time_dropout', 0.0),
            context_encoder_type=config.get('tcbim_context_encoder', 'mlp'),
            num_heads=config.get('transformer_num_heads', config.get('num_heads', 1)),
            conditioning_mode=config.get('tcbim_conditioning', 'full'),
        )
        self.use_dynamic_behavior_intensity = config.get('use_dynamic_behavior_intensity', False)
        self.tdbia_evidence = config.get('tdbia_evidence', 'off')
        if self.tdbia_evidence not in {'off', 'interval'}:
            raise ValueError('tdbia_evidence must be off or interval')
        if config.get('tdbia_variant', 'legacy') != 'legacy':
            raise ValueError('Unsupported tdbia_variant')
        if self.tdbia_evidence != 'off':
            if not self.use_dynamic_behavior_intensity:
                raise ValueError('Interval evidence requires joint relation bias')
            if self._use_time_at('mid'):
                raise ValueError('Keep TCBIM/TSAPE at early or none for this controlled extension')
        self.dynamic_behavior_intensity = None
        if self.use_dynamic_behavior_intensity:
            self.dynamic_behavior_intensity = DynamicBehaviorIntensityBias(
                hidden_size=self.hidden_dims,
                num_heads=self.num_heads,
                bias_dim=config.get('dynamic_intensity_dim', None),
                alpha_max=config.get('dynamic_intensity_alpha_max', 0.05),
                alpha_init=config.get('dynamic_intensity_alpha_init', 0.0),
                temperature=config.get('dynamic_intensity_temperature', 1.0),
                dropout_prob=config.get('dynamic_intensity_dropout', 0.0),
                use_centering=config.get('dynamic_intensity_centering', True),
                layer_norm_eps=config.get('layer_norm_eps', 1e-12),
            )
        #mask
        self.click_only_mask=None
        self.padding_mask = None
        self.attn_mask = None
        #early_fusion
        self.early_fusion = EarlyModel(config)
        #mid_fusion
        self.moe_encoder = MoeEncoder(config)
        self.cross_attention = CrossBlock(config)
        self.apply(self.init_weights)
        self.time_fusion_early.time_encoder.apply(self.time_fusion_early.time_encoder._init_weights)
        self.time_fusion_mid.time_encoder.apply(self.time_fusion_mid.time_encoder._init_weights)
        self.tc_bim.reset_gate_bias()
        if self.dynamic_behavior_intensity is not None:
            self.dynamic_behavior_intensity.reset_parameters()
        if self.tdbia_evidence != 'off':
            self.dynamic_behavior_intensity.interval_evidence = IntervalRelationEvidence(
                self.dynamic_behavior_intensity.bias_dim, self.num_heads,
                rank=config.get('interval_rank', 16), variant=self.tdbia_evidence)

    def _use_time_at(self, stage):
        if not self.use_time:
            return False
        if self.time_integration_stage == 'none':
            return False
        return self.time_integration_stage == stage or self.time_integration_stage == 'both'

    def _use_tsape_at(self, stage):
        return self.time_module == 'tsape' and self._use_time_at(stage)

    def _use_tcbim_at(self, stage):
        return self.time_module == 'tcbim' and self._use_time_at(stage)

    def set2emb(self, u, bs_seqs):
        batch_u_factors = self.user_factors(u.to(self.device)).unsqueeze(-2)
        bs_factors = nn.Softmax(dim=-1)(batch_u_factors * bs_seqs)
        behavior_set_embedding = torch.matmul(bs_factors, self.behavior_emb.weight[1:, :].unsqueeze(0))
        return behavior_set_embedding
    def set2emb_no_personalized(self, bs_seqs):
        
        behavior_set_embedding = torch.matmul(bs_seqs,
                                      self.behavior_emb.weight[1:, :].unsqueeze(0))
        return behavior_set_embedding
    
    def seqsEncoding(self,input_seq,time_seq=None):
        position_ids = torch.arange(self.maxlen, dtype=torch.long,
                                    device=input_seq.device).unsqueeze(0).expand_as(input_seq)
        item_embeddings = self.item_emb(input_seq)
        item_embeddings *= self.item_emb.embedding_dim ** 0.5
        position_embeddings = self.pos_emb(position_ids)
        seq_emb = item_embeddings + position_embeddings
        seq_emb = self.emb_layernorm(seq_emb)
        seq_emb = self.emb_dropout(seq_emb)
        if self._use_tsape_at('mid') and time_seq is not None and torch.any(time_seq >= 0):
            seq_emb = self.time_fusion_mid(
                seq_emb,
                time_seq.float(),
                model_type=self.time_model_type,
            )
        # (b, L, d)
        return seq_emb,item_embeddings,position_embeddings

    def _generate_mask(self, input_ids):
        # construct attention mask
        # (b, L)
        padding_mask = (input_ids > 0).long()
        origin_padding_mask = padding_mask.clone()

        # (b, L) --> (b, 1, 1, L)
        padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
        attn_mask_shape = (1, self.maxlen, self.maxlen)  # (1, L, L)
        # upper triangular, torch.uint8
        attn_mask = torch.triu(torch.ones(attn_mask_shape), diagonal=1)
        # --> bool
        attn_mask = (attn_mask == 0).unsqueeze(1)
        attn_mask = attn_mask.long()

        if self.config['cuda_condition']:
            attn_mask = attn_mask.cuda()

        # (b, 1, 1, L) * (1, 1, L, L)  --> (b, 1, L, L)
        attn_mask = padding_mask * attn_mask
        # (b, 1, L, L)
        attn_mask = (1.0 - attn_mask) * -1e5

        return origin_padding_mask, attn_mask
    
    def _early_forward(self, u, item_emb, pos_emb,bs_emb,target_bs_emb,time_seq=None):

        if self._use_tcbim_at('early') and time_seq is not None and torch.any(time_seq >= 0):
            bs_emb = self.tc_bim(item_emb, bs_emb, time_seq.float())
        time_fusion = self.time_fusion_early if self._use_tsape_at('early') else None
        hidden_states=self.early_fusion(
            u,item_emb,bs_emb,pos_emb,target_bs_emb,self.attn_mask,
            time_seq=time_seq,
            time_fusion=time_fusion,
            time_model_type=self.time_model_type,
        )
        return hidden_states
    def _mid_forward(self, u, seqs_emb, bs_emb,target_bs_emb,behavior_bias=None):
        '''
        b: batch size;
        L: maxlen of seq;
        bt: behavior types num
        
        :param u: (b,)
        :param input_seqs: (b, L)
        :param bs_seqs: (b, L, bt)
        :return: output: (b, L, d)
        '''
 
        X_emp=self.moe_encoder(seqs_emb,bs_emb,self.attn_mask,behavior_bias=behavior_bias)

        return X_emp
    
    def forward(self,users,item_seqs,time_seqs,behaviors_seqs,target_behaviors):
        self.padding_mask, self.attn_mask = self._generate_mask(item_seqs)

        seqs_emb,item_emb,pos_emb=self.seqsEncoding(item_seqs, time_seqs)
        bs_emb=self.set2emb(users,behaviors_seqs)
        target_bs_emb=self.set2emb(users,target_behaviors)

        behavior_bias = None
        if self.dynamic_behavior_intensity is not None:
            behavior_bias = self.dynamic_behavior_intensity(
                seq_emb=seqs_emb,
                behavior_emb=bs_emb,
                attn_mask=self.attn_mask,
            )
  
        X_mid=self._mid_forward(users,seqs_emb,bs_emb,target_bs_emb,behavior_bias=behavior_bias)
        X_early=self._early_forward(users,item_emb,pos_emb,bs_emb,target_bs_emb,time_seqs)
        X=X_mid*self.trade_off+X_early*(1-self.trade_off)
        X=self.cross_attention(target_bs_emb,X,X,self.attn_mask)
        return X
