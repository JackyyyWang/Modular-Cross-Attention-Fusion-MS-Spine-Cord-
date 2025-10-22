from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.network_architecture.modality_prompt_wrapper import ModalityPromptWrapper # Ensure this path is correct
from torch._dynamo import OptimizedModule


class nnUNetTrainerModalityPrompt(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import,
        num_input_channels: int, # This is the number of modalities for the dataset
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ):
        base_net = nnUNetTrainer.build_network_architecture(
            architecture_class_name,
            arch_init_kwargs,
            arch_init_kwargs_req_import,
            num_input_channels, # base_net will receive num_modalities channels from the wrapper
            num_output_channels,
            enable_deep_supervision,
        )
        
        # Determine dimensionality from conv_op specified in plans
        conv_op_name = arch_init_kwargs.get('conv_op', '')
        if 'Conv2d' in conv_op_name:
            dim = 2
        elif 'Conv3d' in conv_op_name:
            dim = 3
        else:
            # Fallback or error if conv_op is not identifiable by its name string.
            # You might need a more robust way to get this, e.g., from patch_size length if available
            # For now, let's raise an error if it's not obvious.
            raise ValueError(f"Could not determine dimensionality from conv_op_name: '{conv_op_name}'. "
                             "Ensure 'conv_op' in plans is 'torch.nn.modules.conv.Conv2d' or 'torch.nn.modules.conv.Conv3d'.")
            
        # num_input_channels is the total number of modalities the dataset has.
        return ModalityPromptWrapper(base_net, num_modalities=num_input_channels, dim=dim)

    def set_deep_supervision_enabled(self, enabled: bool):
        """
        Overrides the base trainer's method to correctly set deep_supervision
        on the base_network when ModalityPromptWrapper is used.
        """
        if self.is_ddp:
            network_module = self.network.module
        else:
            network_module = self.network
        
        if isinstance(network_module, OptimizedModule): 
            network_module = network_module._orig_mod

        if isinstance(network_module, ModalityPromptWrapper):
            base_network_to_modify = network_module.base_network
            if isinstance(base_network_to_modify, OptimizedModule):
                base_network_to_modify._orig_mod.decoder.deep_supervision = enabled
            else:
                base_network_to_modify.decoder.deep_supervision = enabled
        else:
            super().set_deep_supervision_enabled(enabled)
