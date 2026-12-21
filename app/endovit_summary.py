# Prints a Keras-style summary of EndoViT (ViT-B/16 MAE, egeozsoy/EndoViT). Output also saved to endovit_summary.txt
import torch, torch.nn as nn, timm, argparse, numpy as np
from functools import partial
from huggingface_hub import hf_hub_download
from torchinfo import summary
m = timm.models.vision_transformer.VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=0)
sd = torch.load(hf_hub_download('egeozsoy/EndoViT', 'pytorch_model.bin'), map_location='cpu', weights_only=False)
r = m.load_state_dict(sd.get('model', sd), strict=False)
print('missing keys:', len(r.missing_keys), '| unexpected keys:', len(r.unexpected_keys))
s = summary(m, input_size=(1, 3, 224, 224), depth=3, col_names=['input_size', 'output_size', 'num_params'], verbose=0)
print(s); open('endovit_summary.txt', 'w', encoding='utf-8').write(str(s))
