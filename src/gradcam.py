import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple

class GradCAM:
    def __init__(self, model: nn.Module, target_layer_name: str):
        self.model = model
        self.model.eval()
        self.target_layer = self._get_layer_by_name(target_layer_name)
        self.activations = None
        self.gradients = None
        self.hook_handles = []
        self._register_hooks()

    def _get_layer_by_name(self, name: str):
        module = self.model
        for attr in name.split('.'):
            module = getattr(module, attr)
        return module

    def _register_hooks(self):
        def fw_hook(module, inp, out):
            self.activations = out.detach()

        def bw_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.hook_handles.append(self.target_layer.register_forward_hook(fw_hook))
        self.hook_handles.append(self.target_layer.register_backward_hook(bw_hook))

    def remove_hooks(self):
        for h in self.hook_handles:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int = None) -> np.ndarray:
        x = x.requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        loss = logits[:, class_idx].sum()
        self.model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # GAP over HxW
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B,1,H,W]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() + 1e-8)
        return cam
