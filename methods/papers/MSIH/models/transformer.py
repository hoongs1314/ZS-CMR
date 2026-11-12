import torch
import math
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch import Tensor
from typing import Optional, Any, Union, Callable
import torch.nn.functional as F
from transformers import set_seed
import numpy as np

class TransformerEncoderLayerwithAttn(TransformerEncoderLayer):

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 device=None, dtype=None):
        super(TransformerEncoderLayerwithAttn, self).__init__(d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first, norm_first, device, dtype)
    
    def __setstate__(self, state):
        # 恢复状态
        self.__dict__.update(state)
        if 'activation' not in state:
            state['activation'] = self.activation
        super(TransformerEncoderLayer, self).__setstate__(state)
    

        
    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None):
        x = src
        if self.norm_first:
            
            sa_output, attn_weights = self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            # x = x + sa_output
            # x = x + self._ff_block(self.norm2(x))
            
            x = sa_output
            
            # x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            # x = x + self._ff_block(self.norm2(x))
        else:
            sa_output, attn_weights = self._sa_block(x, src_mask, src_key_padding_mask)
            # x = self.norm1(x + sa_output)
            # x = self.norm2(x + self._ff_block(x))
            x = sa_output

        return x, attn_weights
    
    # self-attention block
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]):
        x, attn_weights = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=True)
        
        return self.dropout1(x), attn_weights

    # feed forward block
    def _ff_block(self, x: Tensor):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)
    

class TransformerEncoderwithAttn(TransformerEncoder):
    def __init__(self, encoder_layer, num_layers, norm, enable_nested_tensor=False):
        super(TransformerEncoderwithAttn, self).__init__(encoder_layer, num_layers, norm, enable_nested_tensor)

    def forward(self, src, mask=None, src_key_padding_mask=None):
        
        convert_to_nested = False
        output = src
        first_layer = self.layers[0]
        if isinstance(first_layer, torch.nn.TransformerEncoderLayer):
                    if (not first_layer.norm_first and not first_layer.training and
                            first_layer.self_attn.batch_first and
                            first_layer.self_attn._qkv_same_embed_dim and first_layer.activation_relu_or_gelu and
                            first_layer.norm1.eps == first_layer.norm2.eps and
                            src.dim() == 3 and self.enable_nested_tensor) :
                        if src_key_padding_mask is not None and not output.is_nested and mask is None:
                            tensor_args = (
                                src,
                                first_layer.self_attn.in_proj_weight,
                                first_layer.self_attn.in_proj_bias,
                                first_layer.self_attn.out_proj.weight,
                                first_layer.self_attn.out_proj.bias,
                                first_layer.norm1.weight,
                                first_layer.norm1.bias,
                                first_layer.norm2.weight,
                                first_layer.norm2.bias,
                                first_layer.linear1.weight,
                                first_layer.linear1.bias,
                                first_layer.linear2.weight,
                                first_layer.linear2.bias,
                            )
                            if not torch.overrides.has_torch_function(tensor_args):
                                if not torch.is_grad_enabled() or all([not x.requires_grad for x in tensor_args]):
                                    if output.is_cuda or 'cpu' in str(output.device):
                                        convert_to_nested = True
                                        output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not())

        # 保存每层的输出和注意力权重
        all_layer_outputs = []
        all_attn_weights = []
          
        for mod in self.layers:
            if convert_to_nested:
                output, attn_weights = mod(output, src_mask=mask)
                all_layer_outputs.append(output)      # 记录每层的输出
                all_attn_weights.append(attn_weights) # 记录每层的注意力权重
            else:
                output, attn_weights = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
                all_layer_outputs.append(output)      # 记录每层的输出
                all_attn_weights.append(attn_weights) # 记录每层的注意力权重

        if convert_to_nested:
            output = output.to_padded_tensor(0.)

        if self.norm is not None:
            output = self.norm(output)

        # 返回每层的输出和注意力权重
        return output, all_attn_weights
    
def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))

        

