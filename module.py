import math
import torch
import torch.nn as nn
import torch.nn.functional as F
def gelu(x):
    """
    Implementation of the gelu activation function.
    For information: OpenAI GPT's gelu is slightly different
    (and gives slightly different results):
    0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
    (x + 0.044715 * torch.pow(x, 3))))
    Also see https://arxiv.org/abs/1606.08415

    Reference from: ICLRec: https://github.com/salesforce/ICLRec
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def elu(x, alpha=1.0):
    return torch.where(x > 0, x, alpha * (torch.exp(x) - 1))

ACTIVATION_FUNCTION = {
    "gelu": gelu,
    "relu": F.relu,
    "elu": elu
}
class LayerNorm(nn.Module):
    """
    Construct a layernorm module in the TF style (epsilon inside the square root).
    Reference from: ICLRec: https://github.com/salesforce/ICLRec
    """
    def __init__(self, hidden_size, eps=1e-8):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
class NCELoss(nn.Module):

    def __init__(self, config):
        super(NCELoss, self).__init__()
        self.device = torch.device("cuda" if config['cuda_condition'] else "cpu")
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = config['temperature']

    def forward(self, batch_sample_one, batch_sample_two):
        batch_sample_one = F.normalize(batch_sample_one, p=2, dim=-1)
        batch_sample_two = F.normalize(batch_sample_two, p=2, dim=-1)
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T) / self.temperature
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T) / self.temperature
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        d = sim12.shape[-1]
        mask = torch.eye(d, dtype=torch.long).to(self.device)
        INF = -1e9  # safe negative mask
        sim11[mask == 1] = INF
        sim22[mask == 1] = INF
        
        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        nce_loss = self.criterion(logits, labels)
        return nce_loss
    


class SelfAttention(nn.Module):
    def __init__(self, config):
        super(SelfAttention, self).__init__()
        self.num_heads = config['num_heads']
        self.hidden_dims = config['hidden_dims']
        if self.hidden_dims % self.num_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (self.hidden_dims, self.num_heads)
            )
        self.head_size = int(self.hidden_dims / self.num_heads)
        self.reconstruct_size = self.num_heads * self.head_size

        self.Q = nn.Linear(self.hidden_dims, self.reconstruct_size)
        self.K = nn.Linear(self.hidden_dims, self.reconstruct_size)
        self.V = nn.Linear(self.hidden_dims, self.reconstruct_size)

        self.FCL = nn.Linear(self.reconstruct_size, self.hidden_dims)
        self.Q_layer_norm = LayerNorm(self.hidden_dims)
        self.final_layer_norm = LayerNorm(self.hidden_dims)

    def split_head(self, input):
        split_tensor_shape = input.size()[:-1] + (self.num_heads, self.head_size)
        input = input.view(*split_tensor_shape)
        # (b, h, L, d/h)
        return input.permute(0, 2, 1, 3)

    def forward(self, inputs, mask):
        raise NotImplementedError
class MultiHeadAttention_early(SelfAttention):
    def __init__(self, config):
        super(MultiHeadAttention_early, self).__init__(config)
        self.num_heads = config['transformer_num_heads']
        self.attn_dropout_layer = nn.Dropout(config['transformer_dropout'])
        self.head_size = int(self.hidden_dims / self.num_heads)
    def forward(self, inputs, attn_mask):
            # inputs: (batch, seq_len, hidden_dims)
        batch_size, seq_len, _ = inputs.size()

        Q = self.Q(inputs)  # (batch, seq_len, reconstruct_size)
        K = self.K(inputs)
        V = self.V(inputs)

        Q = self.split_head(Q)  # (batch,num_heads,seq_len,head_size)
        K = self.split_head(K)
        V = self.split_head(V)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1))  # (batch, num_heads, seq_len, seq_len)
        attn_scores = attn_scores / math.sqrt(self.head_size)

        if attn_mask is not None:
            # mask: (batch, 1, 1, seq_len) 或 (batch, 1, seq_len, seq_len)
            attn_scores = attn_scores + attn_mask


        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout_layer(attn_probs)

        attn_output = torch.matmul(attn_probs, V)  # (batch, num_heads, seq_len, head_size)

        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # (batch, seq_len, num_heads, head_size)
        attn_output = attn_output.view(batch_size, seq_len, -1)  # (batch, seq_len, reconstruct_size)

        output = self.FCL(attn_output)
        output = self.final_layer_norm(output + inputs)

        return output
class MultiHeadAttention(SelfAttention):
    def __init__(self, config):
        super(MultiHeadAttention, self).__init__(config)
        self.num_heads = config['num_heads']
        self.attn_dropout_layer = nn.Dropout(config['dropout'])
        self.head_size = int(self.hidden_dims / self.num_heads)
        self.use_behavior_similarity = config.get('use_behavior_relation', True)
        self.independent_behavior_relation = config.get('independent_behavior_relation', False)
        self.behavior_similarity_alpha_max = config.get(
            'behavior_relation_max',
            config.get('joint_bias_max', 0.05),
        )
        behavior_similarity_alpha_init = config.get('behavior_relation_init', 0.0)
        if self.behavior_similarity_alpha_max > 0:
            scaled = max(
                min(behavior_similarity_alpha_init / self.behavior_similarity_alpha_max, 0.999),
                -0.999,
            )
            raw_scale = math.atanh(scaled)
        else:
            raw_scale = 0.0
        self.raw_behavior_similarity_scale = nn.Parameter(torch.full((self.num_heads,), raw_scale))
        self.Q_behavior = nn.Linear(config['hidden_dims'], config['hidden_dims'])
        self.K_behavior = nn.Linear(config['hidden_dims'], config['hidden_dims'])
    def forward(self, inputs, attn_mask, behavior_embeds=None, behavior_bias=None):
            # inputs: (batch, seq_len, hidden_dims)
        batch_size, seq_len, _ = inputs.size()

        Q = self.Q(inputs)  # (batch, seq_len, reconstruct_size)
        K = self.K(inputs)
        V = self.V(inputs)

        Q = self.split_head(Q)  # (batch,num_heads,seq_len,head_size)
        K = self.split_head(K)
        V = self.split_head(V)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1))
        attn_scores = attn_scores / math.sqrt(self.head_size)
        if (self.use_behavior_similarity and behavior_embeds is not None
                and (behavior_bias is not None or self.independent_behavior_relation)):
            Q_behavior = self.split_head(self.Q_behavior(behavior_embeds))
            K_behavior = self.split_head(self.K_behavior(behavior_embeds))
            behavior_scores = torch.matmul(Q_behavior, K_behavior.transpose(-2, -1))
            behavior_scale = self.behavior_similarity_alpha_max * torch.tanh(
                self.raw_behavior_similarity_scale
            )
            behavior_scores = behavior_scores / math.sqrt(self.head_size)
            attn_scores = attn_scores + behavior_scale.view(1, self.num_heads, 1, 1) * behavior_scores
        if behavior_bias is not None:
            attn_scores = attn_scores + behavior_bias

        if attn_mask is not None:
            # mask: (batch, 1, 1, seq_len) 或 (batch, 1, seq_len, seq_len)
            attn_scores = attn_scores + attn_mask


        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout_layer(attn_probs)

        attn_output = torch.matmul(attn_probs, V)

        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # (batch, seq_len, num_heads, head_size)
        attn_output = attn_output.view(batch_size, seq_len, -1)  # (batch, seq_len, reconstruct_size)

        output = self.FCL(attn_output)
        output = self.final_layer_norm(output + inputs)

        return output
class CrossAttention(SelfAttention):
    def __init__(self, config):
        super(CrossAttention, self).__init__(config)
        self.attn_dropout_layer = nn.Dropout(config['dropout'])
    def forward(self, query,key,value, attn_mask):
            # inputs: (batch, seq_len, hidden_dims)
        batch_size, seq_len, _ = query.size()

        Q = self.Q(query)  # (batch, seq_len, reconstruct_size)
        K = self.K(key)
        V = self.V(value)

        Q = self.split_head(Q)  # (batch, seq_len, num_heads, head_size)
        K = self.split_head(K)
        V = self.split_head(V)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1))  # (batch, num_heads, seq_len, seq_len)
        attn_scores = attn_scores / math.sqrt(self.head_size)

        if attn_mask is not None:
            # mask: (batch, 1, 1, seq_len) 或 (batch, 1, seq_len, seq_len)
            attn_scores = attn_scores + attn_mask

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout_layer(attn_probs)

        attn_output = torch.matmul(attn_probs, V)  # (batch, num_heads, seq_len, head_size)

        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # (batch, seq_len, num_heads, head_size)
        attn_output = attn_output.view(batch_size, seq_len, -1)  # (batch, seq_len, reconstruct_size)

        output = self.FCL(attn_output)
        output = self.final_layer_norm(output + query)

        return output
class CrossBlock(nn.Module):
    def __init__(self, config):
        super(CrossBlock, self).__init__()
        self.cross = CrossAttention(config)
        self.ffn = FFNBlock(config)
    def forward(self, query, key, value, attention_mask):
        outputs = self.cross(query, key, value, attention_mask)
        outputs = self.ffn(outputs)
        return outputs   
class FeedForwardNetwork(nn.Module):
    def __init__(self, config):
        super(FeedForwardNetwork, self).__init__()
        self.hidden_dims = config['hidden_dims']
        self.conv1 = nn.Conv1d(self.hidden_dims, self.hidden_dims, kernel_size=(1,))
        self.dropout1 = nn.Dropout(config['dropout'])
        if isinstance(config['ffn_acti'], str):
            self.FFN_acti_fn = ACTIVATION_FUNCTION[config['ffn_acti']]
        else:
            self.FFN_acti_fn = config['ffn_acti']
        self.conv2 = nn.Conv1d(self.hidden_dims, self.hidden_dims, kernel_size=(1,))
        self.dropout2 = nn.Dropout(config['dropout'])
    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.FFN_acti_fn(
            self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)  # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

class MoeEncoder(nn.Module):
    def __init__(self,config):
        super(MoeEncoder,self).__init__()
        self.hidden_dims = config['hidden_dims']
        self.num_experts = config['num_experts']
        self.num_blocks = config['num_blocks']
        self.seqs_blocks = nn.ModuleList()
        for _ in range(self.num_blocks):
            seqs_block = MoeBlock(config)
            self.seqs_blocks.append(seqs_block)
    def forward(self,seqs,behaviors,attention_mask,behavior_bias=None):
        for seqs_block in self.seqs_blocks:
            seqs = seqs_block(seqs,behaviors,attention_mask,behavior_bias=behavior_bias)
        return seqs

class TransformerBlock_early(nn.Module):
    def __init__(self,config):
        super(TransformerBlock_early,self).__init__()
        self.hidden_dims = config['hidden_dims']
        self.attn = MultiHeadAttention_early(config)
        self.ffn = FFNBlock(config)
        self.ln1 = LayerNorm(config['hidden_dims'])
    def forward(self,seqs,attention_mask):
        outputs = self.attn(seqs,attention_mask)

        outputs=self.ln1(seqs+outputs)######
        outputs = self.ffn(outputs)
        return outputs
class Transformer_early(nn.Module):
    def __init__(self,config):
        super(Transformer_early,self).__init__()
        self.num_blocks = config['transformer_num_blocks']
        self.seqs_blocks = nn.ModuleList()
        for _ in range(self.num_blocks):
            seqs_block = TransformerBlock_early(config)
            self.seqs_blocks.append(seqs_block)
    def forward(self,seqs,attention_mask):
        for seqs_block in self.seqs_blocks:
            seqs = seqs_block(seqs,attention_mask)
        return seqs
    
class FFNBlock(nn.Module):
    def __init__(self, config):
        super(FFNBlock, self).__init__()
        self.hidden_dims = config['hidden_dims']
        self.ffn = FeedForwardNetwork(config)
        self.layernorm = LayerNorm(self.hidden_dims)
    def forward(self, inputs):
        outputs = self.ffn(inputs)
        outputs = self.layernorm(outputs)
        return outputs

class Moe(torch.nn.Module):
    def __init__(self, config):
        super(Moe, self).__init__()
        self.hidden_dims = config['hidden_dims']
        self.num_experts = config['num_experts']
        self.dropout_rate = config['dropout']
        self.gate = torch.nn.Embedding(self.hidden_dims, self.num_experts)
        
        self.dropout = torch.nn.Dropout(p=self.dropout_rate)
        self.experts= torch.nn.ModuleList()
        for _ in range(self.num_experts):
            ffn=FeedForwardNetwork(config)
            self.experts.append(ffn)           
        
        
    def forward(self, inputs,behaviors):
        gate_scores = torch.matmul(behaviors, self.gate.weight)
        gate_scores = F.softmax(gate_scores, dim=-1)
            
        expert_outputs = [expert(inputs) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=-1)
            
        outputs = torch.sum(expert_outputs * gate_scores.unsqueeze(-2), dim=-1)
        return outputs

class MoeBlock(torch.nn.Module):
    def __init__(self, config):
        super(MoeBlock, self).__init__()
        self.attn =MultiHeadAttention(config)
        self.moe= Moe(config)
        self.ln1 = nn.LayerNorm(config['hidden_dims'], eps=1e-8)##?
        self.ln2 = nn.LayerNorm(config['hidden_dims'], eps=1e-8)
    def forward(self,seqs,behaviors,attention_mask,behavior_bias=None):
        mha_outputs= self.attn(
            seqs,
            attn_mask=attention_mask,
            behavior_embeds=behaviors,
            behavior_bias=behavior_bias,
        )
        x= self.ln1(seqs + mha_outputs)##?
        seqs = self.moe(x,behaviors)
        seqs = self.ln2(x+seqs)
        return seqs
