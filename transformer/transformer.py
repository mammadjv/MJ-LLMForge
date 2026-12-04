import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .multiheadattention import CMHAttention


class MultiLayerTransformer(nn.Module):
    def __init__(self,
                 seq_len,
                 num_layers=10,
                 embed_dim=512,
                 num_heads=16,
                 dropout=0.2,
                 use_checkpointing=False,
                 use_flash=True,
                 lora_rank=0,
                 kvcache_enabled=False,
                 kvcache_implementation='dynamic',
                ):
        super(MultiLayerTransformer, self).__init__()
        
        self.layers = nn.ModuleList()
        self.use_checkpointing = use_checkpointing
        for _ in range(num_layers):
            self.layers.append(CMHAttention(
                embed_dim=embed_dim,
                dropout=dropout,
                num_heads=num_heads,
                seq_len=seq_len,
                use_flash=use_flash,
                lora_rank=lora_rank,
                kvcache_enabled=kvcache_enabled,
                kvcache_implementation=kvcache_implementation,
            ))

    def forward(self, x, attention_mask=None, current_seq_len=None):
        for layer in self.layers:
            if self.use_checkpointing:
                x = checkpoint(layer, x, attention_mask, current_seq_len, use_reentrant=False, preserve_rng_state=True)

            else:
                x = layer(x, attention_mask, current_seq_len)

        return x

    def clean_kvcache(self):
        for layer in self.layers:
            layer.clean_kvcache()

    def apply_lora(self):
        for layer in self.layers:
            layer.apply_lora()