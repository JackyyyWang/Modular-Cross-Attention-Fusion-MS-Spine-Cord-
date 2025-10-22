import torch
from torch import nn

class ModalityPromptWrapper(nn.Module):
    """Wraps a base segmentation network with per-modality prompt encoders."""

    def __init__(self, base_network: nn.Module, num_modalities: int, dim: int = 3): # Added 'dim' argument
        super().__init__()
        self.base_network = base_network
        self.dim = dim
        
        if self.dim == 2:
            conv_layer = nn.Conv2d
            # For Conv2d, kernel_size should be 2D, e.g., (3,3) or just 3
            kernel_size = 3 
        elif self.dim == 3:
            conv_layer = nn.Conv3d
            # For Conv3d, kernel_size should be 3D, e.g., (3,3,3) or just 3
            kernel_size = 3
        else:
            raise ValueError(f"Unsupported dimension: {self.dim}. Must be 2 or 3.")

        self.prompt_encoders = nn.ModuleList(
            [nn.Sequential(conv_layer(in_channels=1, out_channels=1, kernel_size=kernel_size, padding=1), 
                           nn.ReLU(inplace=True)) 
             for _ in range(num_modalities)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape for 3D: (batch_size, num_modalities, D, H, W)
        # x shape for 2D: (batch_size, num_modalities, H, W)
        
        prompts = []
        for m in range(x.shape[1]): # Iterate over modalities (channel dimension for input x)
            # Slice one modality. For x of shape (B, M, H, W), modality_slice is (B, 1, H, W)
            # For x of shape (B, M, D, H, W), modality_slice is (B, 1, D, H, W)
            modality_slice = x.select(1, m).unsqueeze(1) # Select modality m, keep dim as 1
            
            # Ensure the slice has the correct number of spatial dimensions for the conv layer
            # Conv2d expects (N, C, H, W)
            # Conv3d expects (N, C, D, H, W)
            # The `modality_slice` already has the correct shape after unsqueeze(1)
            
            prompts.append(self.prompt_encoders[m](modality_slice))
        
        # Concatenate processed prompts along the channel dimension
        # Each prompt in `prompts` has shape (B, 1, spatial_dims...)
        # Concatenated x_processed will have shape (B, num_modalities, spatial_dims...)
        x_processed = torch.cat(prompts, dim=1)
        
        return self.base_network(x_processed)
