import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Literal, Tuple


class ModalityFusionModule(nn.Module):
    """Base class for modality fusion modules"""

    def __init__(self, in_channels: int, fusion_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.fusion_channels = fusion_channels

    def forward(self, t2_features: torch.Tensor, prompt_features: torch.Tensor,
                modality_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class AttentionFusion(ModalityFusionModule):
    """Simplified channel-wise attention fusion"""

    def __init__(self, in_channels: int, fusion_channels: int, num_heads: int = 8):
        super().__init__(in_channels, fusion_channels)
        
        # Simple channel attention mechanism
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.channel_attention = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )
        
        # Feature fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels, 3, padding=1),
            nn.GroupNorm(8, in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, t2_features: torch.Tensor, prompt_features: torch.Tensor,
                modality_mask: torch.Tensor) -> torch.Tensor:
        if prompt_features is not None:
            # Concatenate features
            combined = torch.cat([t2_features, prompt_features], dim=1)
            
            # Global pooling for channel attention
            pooled = self.global_pool(combined)
            attention_weights = self.channel_attention(pooled)
            
            # Apply attention to prompt features
            attended_prompts = prompt_features * attention_weights
            
            # Fuse T2 and attended prompt features
            fused = torch.cat([t2_features, attended_prompts], dim=1)
            output = self.fusion_conv(fused)
            
            return output
        else:
            return t2_features


class ConcatenationFusion(ModalityFusionModule):
    """Simple concatenation-based fusion"""

    def __init__(self, in_channels: int, fusion_channels: int):
        super().__init__(in_channels, fusion_channels)
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels * 2, fusion_channels, 3, padding=1),
            nn.GroupNorm(8, fusion_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(fusion_channels, in_channels, 1)
        )

    def forward(self, t2_features: torch.Tensor, prompt_features: torch.Tensor,
                modality_mask: torch.Tensor) -> torch.Tensor:
        if prompt_features is not None:
            # Prompt features are already masked at individual modality level
            fused = torch.cat([t2_features, prompt_features], dim=1)
            return self.conv(fused)
        return t2_features


class AdditionFusion(ModalityFusionModule):
    """Weighted addition-based fusion"""

    def __init__(self, in_channels: int, fusion_channels: int):
        super().__init__(in_channels, fusion_channels)
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels * 2, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, t2_features: torch.Tensor, prompt_features: torch.Tensor,
                modality_mask: torch.Tensor) -> torch.Tensor:
        if prompt_features is not None:
            # Prompt features are already masked at individual modality level
            # Learn adaptive weights
            combined = torch.cat([t2_features, prompt_features], dim=1)
            weights = self.weight_net(combined)

            return t2_features + weights * prompt_features
        return t2_features


class ModularFusionWrapper(nn.Module):
    """
    Wrapper that implements modular design with T2 as primary branch
    and other modalities as prompts with flexible fusion
    """

    def __init__(self,
                 base_network: nn.Module,
                 num_modalities: int = 4,
                 fusion_type: Literal["attention", "concatenation", "addition"] = "attention",
                 fusion_channels: int = 64,
                 t2_only_mode: bool = False):
        super().__init__()
        self.base_network = base_network
        self.num_modalities = num_modalities
        self.fusion_type = fusion_type
        self.t2_only_mode = t2_only_mode

        # Get number of channels from first conv layer
        first_conv = None
        for module in base_network.modules():
            if isinstance(module, (nn.Conv3d, nn.Conv2d)):
                first_conv = module
                break

        if first_conv is None:
            raise ValueError("Could not find first convolution layer in base network")

        self.base_channels = first_conv.out_channels

        # T2 encoder (primary branch)
        self.t2_encoder = nn.Sequential(
            nn.Conv3d(1, self.base_channels, 3, padding=1),
            nn.GroupNorm(8, self.base_channels),
            nn.ReLU(inplace=True)
        )

        if not t2_only_mode:
            # Prompt encoders for other modalities
            self.prompt_encoders = nn.ModuleList([
                nn.Sequential(
                    nn.Conv3d(1, self.base_channels, 3, padding=1),
                    nn.GroupNorm(8, self.base_channels),
                    nn.ReLU(inplace=True)
                ) for _ in range(num_modalities - 1)
            ])

            # Fusion module
            if fusion_type == "attention":
                self.fusion = AttentionFusion(self.base_channels, fusion_channels)
            elif fusion_type == "concatenation":
                self.fusion = ConcatenationFusion(self.base_channels, fusion_channels)
            elif fusion_type == "addition":
                self.fusion = AdditionFusion(self.base_channels, fusion_channels)
            else:
                raise ValueError(f"Unknown fusion type: {fusion_type}")

        # Replace first conv of base network to accept fused features
        first_conv.in_channels = self.base_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, M, D, H, W) where M is number of modalities
        Returns:
            Segmentation output
        """
        B, M, D, H, W = x.shape

        # Extract T2 (always first modality)
        t2_input = x[:, 0:1, :, :, :]
        t2_features = self.t2_encoder(t2_input)

        if not self.t2_only_mode and M > 1:
            # Create modality mask (1 if modality present, 0 if missing)
            modality_mask = (x.sum(dim=(2, 3, 4)) != 0).float()[:, 1:]  # Exclude T2

            # Process other modalities as prompts and apply masks individually
            prompt_features = []
            for i in range(1, min(M, self.num_modalities)):
                prompt_input = x[:, i:i + 1, :, :, :]
                encoder_idx = i - 1
                if encoder_idx < len(self.prompt_encoders):
                    prompt_feat = self.prompt_encoders[encoder_idx](prompt_input)
                    # Apply modality mask for this specific modality
                    if encoder_idx < modality_mask.shape[1]:
                        mask = modality_mask[:, encoder_idx:encoder_idx+1, None, None, None]
                        prompt_feat = prompt_feat * mask
                    prompt_features.append(prompt_feat)

            if prompt_features:
                # Sum all prompt features (already masked)
                prompt_features_combined = torch.stack(prompt_features, dim=0).sum(dim=0)
                # Apply fusion (no need to pass modality_mask since it's already applied)
                fused_features = self.fusion(t2_features, prompt_features_combined, None)
            else:
                fused_features = t2_features
        else:
            fused_features = t2_features

        # Pass through base network
        return self.base_network(fused_features)

    @property
    def decoder(self):
        return self.base_network.decoder


class TwoStageDetectionWrapper(nn.Module):
    """
    Two-stage refinement network specifically designed for spinal cord lesion detection:
    1. Initial segmentation stage: Standard network for initial predictions
    2. Refinement stage: Network that processes input + initial predictions for refinement
    
    This approach is much more stable than resolution-based cascading.
    """

    def __init__(self,
                 initial_network: nn.Module,
                 refinement_network: nn.Module,
                 num_modalities: int = 4,
                 fusion_type: str = "attention",
                 fusion_channels: int = 64,
                 t2_only_mode: bool = False,
                 coarse_scale_factor: float = 0.5):  # Keep parameter for compatibility
        super().__init__()

        # Stage 1: Initial segmentation with standard modular fusion
        self.initial_stage = ModularFusionWrapper(
            initial_network, num_modalities, fusion_type,
            fusion_channels, t2_only_mode
        )

        # Stage 2: Refinement network that takes input + initial predictions
        # The refinement network will receive num_modalities + num_classes inputs
        self.refinement_stage = ModularFusionWrapper(
            refinement_network, num_modalities + 2, fusion_type,  # +2 for background+lesion predictions
            fusion_channels, t2_only_mode
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Two-stage refinement approach for spinal cord lesion detection:
        1. Initial stage: Standard segmentation 
        2. Refinement stage: Process input + initial predictions for better accuracy
        """
        B, M, D, H, W = x.shape
        
        # Stage 1: Initial segmentation
        initial_pred = self.initial_stage(x)
        
        # Convert initial predictions to probability maps for refinement input
        if isinstance(initial_pred, (list, tuple)):
            # Handle deep supervision - use main prediction
            initial_prob = F.softmax(initial_pred[0], dim=1)
        else:
            initial_prob = F.softmax(initial_pred, dim=1)
        
        # Stage 2: Refinement with input + initial predictions
        # Concatenate original input with initial prediction probabilities
        x_with_initial = torch.cat([x, initial_prob], dim=1)  # Shape: (B, M+2, D, H, W)
        
        # Process through refinement stage
        refined_pred = self.refinement_stage(x_with_initial)
        
        # Return both predictions
        return {
            'initial': initial_pred,
            'refined': refined_pred
        }

    @property
    def decoder(self):
        return self.refinement_stage.decoder