"""G1 (revision E9): the ResU-Net generator of CAPS / L1 trained adversarially with a two-scale 3D PatchGAN.

Two conditions with exactly the same generator, data, discriminator and optimisation; only the pixel term differs:
  nnUNetTrainerMRCT_GAN_L1          pixel term = L1                                   ("L1 + adv")
  nnUNetTrainerMRCT_GAN_CAPS_T1C    pixel term = CAPS loss (L1 + AFP + Dice + boundary Dice, weights 1, S_aux T1c)
                                                                                      ("CAPS + adv")
Generator, plans, data loader (patches 96x160x160, batch 2, 250 updates per epoch, no augmentation, tumor masks
loaded for both conditions so that patch sampling is identical) and inference are those of
nnUNetTrainerMRCT_mae / nnUNetTrainerMRCT_CAPS. Job handling (SIGUSR1 -> checkpoint_latest + exit 3, atomic
checkpoints, checkpoint_latest every 10 epochs) is inherited from nnUNetTrainerMRCT_MaskSupervised; checkpoints also
hold the discriminator and its optimiser, so `nnUNetv2_train ... --c` resumes the GAN exactly.

Adversarial recipe of our ISBI 2027 GAN arms (pix2pixHD form, synthesis/trainers/adam_gan_trainer.py):
  loss_G = 100 * pixel + 1 * LSGAN(D(x, G(x)), real) + 10 * FM(D(x, G(x)), D(x, y))
  loss_D = 0.5 * (LSGAN(D(x, y), real) + LSGAN(D(x, G(x).detach()), fake))
  order per update: D loss backward, D frozen, G loss backward, one G step and one D step (one shared GradScaler,
  initial scale 128); Adam (0.5, 0.999), no weight decay, no gradient clipping;
  lr 2e-4 set before every update, constant for the first half of the epochs, then linear to 0 at the last epoch.
  Default 200 epochs x 250 updates (ISBI GAN horizon). Validation loss (checkpoint_best) = pixel term only.
Precision (ISBI GAN arms: precision.generator_autocast = bfloat16, train_autocast = float16, inference_autocast =
  bfloat16): the generator runs under bfloat16 autocast and returns float32 (BF16Network wrapper, also at inference);
  the pixel loss, S_aux and the discriminator keep the float16 autocast of the fork trainers. Rationale: the first G1
  runs (generator in float16) diverged (CAPS T1c, epoch 85: non-finite validation, then non-finite D loss);
  bfloat16 has the float32 exponent range. Both conditions (L1, CAPS) use this same precision.
"""
import os

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.loss.caps import CAPSLoss
from nnunetv2.training.loss.patchgan3d import MultiScaleD, adversarial, feature_matching
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_MaskSupervised import \
    nnUNetTrainerMRCT_MaskSupervised
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.bf16_network import BF16Network
from nnunetv2.utilities.collate_outputs import collate_outputs


class _L1WithComponents(torch.nn.Module):
    """L1 called as loss(prediction, target, mask) (mask ignored), exposing last_components like CAPSLoss."""

    def __init__(self):
        super().__init__()
        self.last_components = {}

    def forward(self, pred, target, mask):
        l1 = torch.nn.functional.l1_loss(pred, target)
        self.last_components = {'l1': l1.item()}
        return l1


class _NoOpScheduler:
    """The learning rate is set before every update in train_step (nnUNetTrainer calls step(epoch) every epoch)."""

    def step(self, *args, **kwargs):
        pass


class nnUNetTrainerMRCT_GAN(nnUNetTrainerMRCT_MaskSupervised):
    pixel_weight, adversarial_weight, fm_weight = 100., 1., 10.
    d_width, d_scales, d_layers = 64, 2, 3
    gan_lr, gan_betas = 2e-4, (0.5, 0.999)
    grad_scaler_init = 128.

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 200
        self.num_iterations_per_epoch = 250
        self.initial_lr = self.gan_lr
        self.weight_decay = 0.
        self.disc, self.optimizer_d = None, None

    # ---- model, optimisers ----------------------------------------------------------------------------------------
    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        # same ResU-Net as the L1 / CAPS generators, run under bfloat16 autocast (see the module docstring)
        return BF16Network(nnUNetTrainer.build_network_architecture(
            architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import, num_input_channels,
            num_output_channels, enable_deep_supervision))

    def set_deep_supervision_enabled(self, enabled: bool):
        self.network.net.decoder.deep_supervision = enabled

    def _build_pixel_loss(self):
        raise NotImplementedError('nnUNetTrainerMRCT_GAN is abstract: use a subclass')

    def _build_loss(self):
        return self._build_pixel_loss()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.gan_lr, betas=self.gan_betas, weight_decay=0.)
        return optimizer, _NoOpScheduler()

    def initialize(self):
        was = self.was_initialized
        super().initialize()
        if not was:
            if self.is_ddp:
                raise NotImplementedError('GAN trainers are single-GPU')
            self.disc = MultiScaleD(source_channels=self.num_input_channels, width=self.d_width,
                                    scales=self.d_scales, layers=self.d_layers).to(self.device)
            self.optimizer_d = torch.optim.Adam(self.disc.parameters(), lr=self.gan_lr, betas=self.gan_betas,
                                                weight_decay=0.)
            # ISBI GAN recipe (grad_scaler_init 128): with the x100 pixel term the default initial scale (65536)
            # overflows for the first ~10 updates; a resumed run restores the saved scaler state afterwards
            if self.device.type == 'cuda':
                self.grad_scaler = torch.amp.GradScaler('cuda', init_scale=self.grad_scaler_init)
            n_g = sum(p.numel() for p in self.network.parameters())
            n_d = sum(p.numel() for p in self.disc.parameters())
            self.print_to_log_file(f'GAN: generator {n_g / 1e6:.2f} M parameters, discriminator {n_d / 1e6:.2f} M; '
                                   f'loss_G = {self.pixel_weight} * pixel + {self.adversarial_weight} * LSGAN + '
                                   f'{self.fm_weight} * FM; Adam {self.gan_betas}, lr {self.gan_lr} constant for '
                                   f'{self.num_epochs // 2} epochs then linear to 0 at {self.num_epochs}; generator bfloat16, '
                                   f'losses and discriminator float16')

    def _lr(self, update: int) -> float:
        boundary = (self.num_epochs // 2) * self.num_iterations_per_epoch
        end = self.num_epochs * self.num_iterations_per_epoch
        return self.gan_lr * (1. if update < boundary else max(0., (end - update) / (end - boundary)))

    # ---- training ---------------------------------------------------------------------------------------------------
    def on_train_epoch_start(self):
        # set the lr of the first update before nnUNetTrainer prints and logs it
        self._update = self.current_epoch * self.num_iterations_per_epoch
        for opt in (self.optimizer, self.optimizer_d):
            for g in opt.param_groups:
                g['lr'] = self._lr(self._update)
        super().on_train_epoch_start()
        self.disc.train()

    def on_train_end(self):
        super().on_train_end()           # saves checkpoint_final (+ discriminator) and deletes checkpoint_latest
        orphan = self._disc_file(join(self.output_folder, 'checkpoint_latest.pth'))
        if self.local_rank == 0 and os.path.isfile(orphan):
            os.remove(orphan)

    def train_step(self, batch: dict) -> dict:
        data, target, mask = self._to_device(batch)
        lr = self._lr(self._update)
        self._update += 1
        for opt in (self.optimizer, self.optimizer_d):
            for g in opt.param_groups:
                g['lr'] = lr
            opt.zero_grad(set_to_none=True)

        with self._autocast():
            output = self.network(data)
            pixel = self.loss(output, target, mask)
        # discriminator loss, back-propagated into D only (the generated volume is detached)
        self.disc.requires_grad_(True)
        with self._autocast():
            d_loss = .5 * (adversarial(self.disc(data, target), True)
                           + adversarial(self.disc(data, output.detach()), False))
        if not torch.isfinite(d_loss):
            raise RuntimeError(f'non-finite discriminator loss at epoch {self.current_epoch}')
        self.grad_scaler.scale(d_loss).backward()
        # generator loss with D frozen
        self.disc.requires_grad_(False)
        with self._autocast():
            fake = self.disc(data, output)
            with torch.no_grad():
                real = self.disc(data, target)
            adv = adversarial(fake, True)
            fm = feature_matching(fake, real, self.d_layers)
            loss = self.pixel_weight * pixel + self.adversarial_weight * adv + self.fm_weight * fm
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite generator loss at epoch {self.current_epoch}')
        self.grad_scaler.scale(loss).backward()
        scale = self.grad_scaler.get_scale()
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.step(self.optimizer_d)
        self.grad_scaler.update()
        self.disc.requires_grad_(True)
        out = {'loss': loss.detach().cpu().numpy(), 'pixel': float(pixel.detach()), 'adv_G': float(adv.detach()),
               'fm': float(fm.detach()), 'adv_D': float(d_loss.detach()),
               'amp_skipped': float(self.grad_scaler.get_scale() < scale)}
        out.update({f'pix_{k}': v for k, v in self.loss.last_components.items()})
        return out

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        o = collate_outputs(train_outputs)
        keys = [k for k in o if k != 'loss']
        self.print_to_log_file('train components: ' + ', '.join(f'{k} {np.mean(o[k]):.4f}' for k in keys)
                               + f' | peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB')
        skipped = int(np.sum(o['amp_skipped']))
        if skipped > max(2, .05 * self.num_iterations_per_epoch):
            raise RuntimeError(f'AMP skipped {skipped} updates in epoch {self.current_epoch}: stopped for inspection')

    # ---- checkpoints with the discriminator ---------------------------------------------------------------------------
    def save_checkpoint(self, filename: str) -> None:
        super().save_checkpoint(filename)            # atomic write of the nnU-Net checkpoint (generator)
        if self.local_rank == 0 and not self.disable_checkpointing and self.disc is not None:
            tmp = filename + '.d.tmp'
            torch.save({'disc_weights': self.disc.state_dict(), 'disc_optimizer_state': self.optimizer_d.state_dict()},
                       tmp)
            os.replace(tmp, self._disc_file(filename))

    @staticmethod
    def _disc_file(filename: str) -> str:
        return filename[:-len('.pth')] + '_discriminator.pth' if filename.endswith('.pth') else filename + '_disc'

    def load_checkpoint(self, filename_or_checkpoint) -> None:
        super().load_checkpoint(filename_or_checkpoint)
        if not isinstance(filename_or_checkpoint, str):
            raise RuntimeError('GAN trainers resume from a checkpoint file (the discriminator is stored next to it)')
        dfile = self._disc_file(filename_or_checkpoint)
        if not os.path.isfile(dfile):
            raise FileNotFoundError(f'discriminator checkpoint {dfile} missing: cannot resume the GAN exactly')
        ck = torch.load(dfile, map_location=self.device, weights_only=False)
        self.disc.load_state_dict(ck['disc_weights'])
        self.optimizer_d.load_state_dict(ck['disc_optimizer_state'])
        self.print_to_log_file(f'discriminator restored from {dfile}')


class nnUNetTrainerMRCT_GAN_L1(nnUNetTrainerMRCT_GAN):
    """G1 'L1 + adv'."""

    def _build_pixel_loss(self):
        return _L1WithComponents()


class nnUNetTrainerMRCT_GAN_CAPS_T1C(nnUNetTrainerMRCT_GAN):
    """G1 'CAPS + adv' for a missing T1c (CAPS loss weights 1/1/1/1, AFP summed over levels, S_aux T1c)."""
    target_modality = 't1c'

    def _build_pixel_loss(self):
        return CAPSLoss(self.target_modality, weights=(1., 1., 1., 1.), afp_reduction='sum', device=self.device)


class nnUNetTrainerMRCT_GAN_CAPS_T1N(nnUNetTrainerMRCT_GAN_CAPS_T1C):
    """G1 'CAPS + adv' for a missing T1n (S_aux T1n); otherwise identical to the T1c variant."""
    target_modality = 't1n'


class nnUNetTrainerMRCT_GAN_CAPS_T2F(nnUNetTrainerMRCT_GAN_CAPS_T1C):
    """G1 'CAPS + adv' for a missing T2f (S_aux T2f); otherwise identical to the T1c variant."""
    target_modality = 't2f'


class nnUNetTrainerMRCT_GAN_CAPS_T2W(nnUNetTrainerMRCT_GAN_CAPS_T1C):
    """G1 'CAPS + adv' for a missing T2w (S_aux T2w); otherwise identical to the T1c variant."""
    target_modality = 't2w'


# ---- short variants for smoke tests (4 epochs x 20 updates; the end-of-training validation uses 3 held-out cases) ----
class _SmokeSplit:
    def do_split(self):
        tr_keys, val_keys = super().do_split()
        return tr_keys, sorted(val_keys)[:3]


class nnUNetTrainerMRCT_GAN_L1_smoke(_SmokeSplit, nnUNetTrainerMRCT_GAN_L1):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 4, 20, 5
        self.save_every = 2


class nnUNetTrainerMRCT_GAN_CAPS_T1C_smoke(_SmokeSplit, nnUNetTrainerMRCT_GAN_CAPS_T1C):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 4, 20, 5
        self.save_every = 2
