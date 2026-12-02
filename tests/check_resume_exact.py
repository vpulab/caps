"""Check that resuming from a checkpoint restores the full training state exactly.

Trains 2 epochs, then loads the written checkpoint into a fresh trainer (as the next link of a chained training does)
and compares with the state of the original trainer: network weights, SGD momentum buffers, grad-scaler state, epoch
counter, logged losses, best-loss tracker, network output on a fixed input, and the learning rate of the next epoch
(nnU-Net polynomial schedule). The patch-sampling random state is not part of nnU-Net checkpoints by design.
Usage (GPU): python check_resume_exact.py <dataset name or id> [trainer]
"""
import sys

import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile

import nnunetv2
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class


def main():
    dataset = maybe_convert_to_dataset_name(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else 'nnUNetTrainerMRCT_L1_TumorL1'
    cls = recursive_find_python_class(join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), name,
                                      'nnunetv2.training.nnUNetTrainer')
    plans = load_json(join(nnUNet_preprocessed, dataset, 'nnResUNetPlans.json'))
    dataset_json = load_json(join(nnUNet_preprocessed, dataset, 'dataset.json'))
    dev = torch.device('cuda')

    t = cls(plans, '3d_fullres', 0, dataset_json, device=dev)
    t.num_epochs, t.num_iterations_per_epoch, t.num_val_iterations_per_epoch = 2, 5, 2
    t.run_training()
    ck = join(t.output_folder, 'checkpoint_final.pth')
    assert isfile(ck) and isfile(join(t.output_folder, 'checkpoint_best.pth')), 'checkpoints missing'

    t2 = cls(plans, '3d_fullres', 0, dataset_json, device=dev)   # default schedule (1000 epochs), like a real link
    t2.initialize()
    t2.load_checkpoint(ck)

    sd1, sd2 = t.network.state_dict(), t2.network.state_dict()
    assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1), 'network weights differ'
    o1, o2 = t.optimizer.state_dict(), t2.optimizer.state_dict()
    assert o1['state'].keys() == o2['state'].keys() and len(o1['state']) > 0
    for k in o1['state']:
        for n, v in o1['state'][k].items():
            assert torch.equal(v, o2['state'][k][n]) if torch.is_tensor(v) else v == o2['state'][k][n], f'optimizer {k}.{n}'
    for g1, g2 in zip(o1['param_groups'], o2['param_groups']):
        for key in ('momentum', 'nesterov', 'weight_decay'):
            assert g1[key] == g2[key], key
    if t.grad_scaler is not None:
        assert t.grad_scaler.state_dict() == t2.grad_scaler.state_dict(), 'grad scaler differs'
    assert t2.current_epoch == 2, t2.current_epoch
    assert t2.logger.my_fantastic_logging['train_losses'] == t.logger.my_fantastic_logging['train_losses']
    assert t2._best_ema == t._best_ema

    t.network.eval(); t2.network.eval()
    x = torch.randn(1, 3, *t.configuration_manager.patch_size, device=dev)
    with torch.no_grad():
        assert torch.equal(t.network(x), t2.network(x)), 'network outputs differ after reload'

    t2.lr_scheduler.step(t2.current_epoch)
    expected = t2.initial_lr * (1 - t2.current_epoch / t2.num_epochs) ** 0.9
    lr = t2.optimizer.param_groups[0]['lr']
    assert abs(lr - expected) < 1e-12, (lr, expected)
    print(f'RESUME_EXACT_OK: {name} | weights, {len(o1["state"])} momentum buffers, grad scaler, epoch '
          f'{t2.current_epoch}, losses and best loss restored; identical outputs; next lr {lr:.6f} (= poly schedule)')


if __name__ == '__main__':
    main()
