import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Tuple, List
import numpy as np
from torch import autocast
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.network_architecture.modular_fusion_wrapper import (
    ModularFusionWrapper, TwoStageDetectionWrapper
)
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager
import pydoc


class nnUNetTrainerModularFusion(nnUNetTrainer):
    """
    Trainer implementing modular fusion with T2 as primary branch.
    Supports different fusion types and T2-only mode via CLI arguments.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # Add custom parameters before parent init
        self.fusion_type = "attention"
        self.fusion_channels = 64
        self.t2_only_mode = False
        self.use_two_stage = False
        self.num_classes = 2
        # Corrected call to the parent constructor
        super().__init__(plans, configuration, fold, dataset_json, device=device)

    @staticmethod
    def add_custom_cli_args(parser):
        """Add custom command line arguments"""
        parser.add_argument('--fusion_type', type=str, default='attention',
                            choices=['attention', 'concatenation', 'addition'],
                            help='Type of modality fusion to use')
        parser.add_argument('--fusion_channels', type=int, default=64,
                            help='Number of channels for fusion module')
        parser.add_argument('--t2_only', action='store_true',
                            help='Use T2-only mode (no fusion with other modalities)')
        parser.add_argument('--two_stage', action='store_true',
                            help='Use two-stage refinement approach (initial + refinement)')
        parser.add_argument('--coarse_scale', type=float, default=0.5,
                            help='Legacy parameter - kept for compatibility (not used in refinement approach)')
        return parser

    def process_custom_cli_args(self, args):
        """Process custom CLI arguments"""
        self.fusion_type = args.fusion_type
        self.fusion_channels = args.fusion_channels
        self.t2_only_mode = args.t2_only
        self.use_two_stage = args.two_stage
        self.coarse_scale_factor = getattr(args, 'coarse_scale', 0.5)

        self.print_to_log_file(f"Fusion configuration:")
        self.print_to_log_file(f"  - Fusion type: {self.fusion_type}")
        self.print_to_log_file(f"  - Fusion channels: {self.fusion_channels}")
        self.print_to_log_file(f"  - T2-only mode: {self.t2_only_mode}")
        self.print_to_log_file(f"  - Two-stage refinement: {self.use_two_stage}")
        if self.use_two_stage:
            self.print_to_log_file(f"  - Approach: Initial prediction + refinement (not cascaded)")

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels = 2,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        """
        Build network with modular fusion wrapper
        """
        num_modalities = 4 #len(dataset_json.get('channel_names', {}))

        # Fix TypeError: ensure arch_init_kwargs_req_import is iterable
        if arch_init_kwargs_req_import is not None and hasattr(arch_init_kwargs_req_import, '__iter__'):
            for kw in arch_init_kwargs_req_import:
                if kw in arch_init_kwargs and arch_init_kwargs[kw] is not None:
                    arch_init_kwargs[kw] = pydoc.locate(arch_init_kwargs[kw])

        network_class = pydoc.locate(architecture_class_name)
        arch_init_kwargs_copy = arch_init_kwargs.copy()

        # Use default values for modular fusion configuration during inference
        # These can be overridden during training via command line arguments
        fusion_type = "attention"  # Default fusion type
        fusion_channels = 32  # Default fusion channels
        t2_only_mode = False  # Default to multi-modal
        use_two_stage = False  # Default to single stage
        coarse_scale_factor = 0.5  # Default scale factor for two-stage
        
        if use_two_stage:
            # Two-stage refinement approach: both networks use same configuration for stability
            
            # Initial network: Standard configuration
            initial_network = network_class(input_channels=32, num_classes=num_output_channels,
                                          deep_supervision=enable_deep_supervision, **arch_init_kwargs_copy)

            # Refinement network: Same configuration 
            # The wrapper will handle additional input channels (input + initial predictions)
            refinement_network = network_class(input_channels=32, num_classes=num_output_channels,
                                             deep_supervision=enable_deep_supervision, **arch_init_kwargs_copy)

            network = TwoStageDetectionWrapper(initial_network, refinement_network, num_modalities, fusion_type,
                                               fusion_channels, t2_only_mode, coarse_scale_factor)
        else:
            base_network = network_class(input_channels=32, num_classes=num_output_channels,
                                         deep_supervision=enable_deep_supervision, **arch_init_kwargs_copy)
            network = ModularFusionWrapper(base_network, num_modalities, fusion_type, fusion_channels, t2_only_mode)

        return network

    def _init_network_weights(self, module):
        for m in module.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _build_loss(self):
        loss_args = {
            'soft_dice_kwargs': {'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False,
                                 'ddp': self.is_ddp},
            'ce_kwargs': {},
            'weight_ce': 1,
            'weight_dice': 1,
            'ignore_label': self.label_manager.ignore_label
        }

        if self.use_two_stage:
            deep_supervision_weights = None
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                deep_supervision_weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                deep_supervision_weights[-1] = 0
                deep_supervision_weights = deep_supervision_weights / deep_supervision_weights.sum()

            loss = TwoStageLoss(**loss_args, coarse_weight=0.3, deep_supervision_weights=deep_supervision_weights)
        else:
            loss = DC_and_CE_loss(**loss_args)
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                weights[-1] = 0
                weights = weights / weights.sum()
                loss = DeepSupervisionWrapper(loss, weights)

        return loss

    def train_step(self, batch: dict) -> dict:
        data, target = batch['data'], batch['target']
        data = data.to(self.device, non_blocking=True)
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) else target.to(
            self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True):
            output = self.network(data)
            l = self.loss(output, target)

        self.grad_scaler.scale(l).backward()
        self.grad_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()

        return {'loss': l.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else torch.no_grad():
            output = self.network(data)
            if self.use_two_stage:
                # Use refined prediction for validation metrics
                output_for_loss = output['refined']
            else:
                output_for_loss = output
            del data
            l = self.loss(output, target)

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output_for_loss = output_for_loss[0]
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output_for_loss.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output_for_loss) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output_for_loss.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output_for_loss.shape, device=output_for_loss.device,
                                                        dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}


class TwoStageLoss(nn.Module):
    def __init__(self, soft_dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, ignore_label=None, coarse_weight=0.3,
                 deep_supervision_weights=None):
        super().__init__()
        self.ignore_label = ignore_label
        self.coarse_weight = coarse_weight
        self.deep_supervision_weights = deep_supervision_weights
        self.ce = nn.CrossEntropyLoss(reduction='none', **ce_kwargs)
        self.dc = MemoryEfficientSoftDiceLoss(**soft_dice_kwargs)
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice

    def forward(self, net_output: dict, target: Union[torch.Tensor, List[torch.Tensor]]):
        initial_pred = net_output['initial']
        refined_pred = net_output['refined']

        # Initial loss - standard loss computation
        if self.deep_supervision_weights is not None and isinstance(initial_pred, (list, tuple)):
            # Deep supervision for initial prediction
            initial_loss = 0
            for i in range(len(initial_pred)):
                if self.deep_supervision_weights[i] != 0:
                    l = self._compute_loss(initial_pred[i], target[i])
                    initial_loss += self.deep_supervision_weights[i] * l
        else:
            # No deep supervision
            initial_target = target if not isinstance(target, list) else target[0]
            initial_loss = self._compute_loss(initial_pred, initial_target)

        # Refined loss - standard loss computation (same resolution)
        if self.deep_supervision_weights is not None and isinstance(refined_pred, (list, tuple)):
            # Deep supervision for refined prediction
            refined_loss = 0
            for i in range(len(refined_pred)):
                if self.deep_supervision_weights[i] != 0:
                    l = self._compute_loss(refined_pred[i], target[i])
                    refined_loss += self.deep_supervision_weights[i] * l
        else:
            # No deep supervision
            refined_target = target if not isinstance(target, list) else target[0]
            refined_loss = self._compute_loss(refined_pred, refined_target)

        # Weight the losses: focus more on refined prediction
        return 0.3 * initial_loss + 0.7 * refined_loss

    def _compute_loss(self, output, target):
        # Handle target format
        if target.ndim == output.ndim and target.shape[1] == 1:
            # Target has shape (B, 1, D, H, W) - squeeze channel dimension
            target_for_ce = target.squeeze(1).long()
        else:
            # Target has shape (B, D, H, W) - use as is
            target_for_ce = target.long()

        ce_loss = self.ce(output, target_for_ce)

        if self.ignore_label is not None:
            mask = (target_for_ce != self.ignore_label).float()
            ce_loss = (ce_loss * mask).sum() / torch.clip(mask.sum(), min=1e-8)
        else:
            ce_loss = ce_loss.mean()

        dice_loss = self.dc(output, target)
        return self.weight_ce * ce_loss + self.weight_dice * dice_loss