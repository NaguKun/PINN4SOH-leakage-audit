import os
_cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
from Model.Model import PINN
from main_XJTU import load_data as load_XJTU_data
from main_HUST import load_HUST_data
from main_MIT import load_MIT_data
from dataloader.dataloader import TJUdata, XJTUdata, HUSTdata, MITdata
import argparse
import random
import sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pcdvn'))
from harness import battery_split

# main_XJTU / main_HUST / main_MIT set CUDA_VISIBLE_DEVICES on import; restore the caller's setting
if _cuda_visible is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _cuda_visible

# chemistry of each dataset, selects the gray-box degradation law
CHEMISTRY = {'XJTU': 'ncm', 'HUST': 'lfp', 'TJU': 'ncm', 'MIT': 'lfp'}
XJTU_BATCHES = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
TJU_BATCHES = ['0', '1', '2']


def load_TJU_data(args):
    '''
    Same split as main_TJU.load_TJU_data (in_same_batch=True), but with sorted directory listings:
    the original indexes os.listdir() output, whose order depends on the file system.
    '''
    root = 'data/TJU data'
    data = TJUdata(root=root, args=args)
    mod = [(5, 9), (4, 8), (5, 9)]
    batch = int(args.batch)
    batch_root = os.path.join(root, sorted(os.listdir(root))[batch])
    train_list, test_list = [], []
    for i, f in enumerate(sorted(os.listdir(batch_root))):
        if (i + 1) % 10 in mod[batch]:
            test_list.append(os.path.join(batch_root, f))
        else:
            train_list.append(os.path.join(batch_root, f))
    train_loader = data.read_all(specific_path_list=train_list)
    test_loader = data.read_all(specific_path_list=test_list)
    return {'train': train_loader['train_2'], 'valid': train_loader['valid_2'], 'test': test_loader['test_3']}


LOADERS = {'XJTU': load_XJTU_data, 'HUST': load_HUST_data, 'TJU': load_TJU_data, 'MIT': load_MIT_data}
DATA_CLASSES = {'XJTU': (XJTUdata, 'data/XJTU data'), 'HUST': (HUSTdata, 'data/HUST data'),
                'TJU': (TJUdata, 'data/TJU data'), 'MIT': (MITdata, 'data/MIT data')}


def load_group(args):
    '''
    Test batteries as in the original scripts (sorted listings, shared with pcdvn/harness.py).
    val_split='sample': validation = random 20% of the training samples (original pipeline);
    val_split='battery': every 5th training battery is held out for validation and early stopping.
    The training batteries are always read first, so training statistics come from them only.
    '''
    train_list, test_list, _ = battery_split(args.data, args.batch)
    cls, root = DATA_CLASSES[args.data]
    data = cls(root=root, args=args)
    if args.val_split == 'battery':
        val_list = [p for i, p in enumerate(train_list) if i % 5 == 4]
        fit = data.read_all(specific_path_list=[p for p in train_list if p not in val_list])
        train, valid = fit['all'], data.read_all(specific_path_list=val_list)['test_3']
    else:
        fit = data.read_all(specific_path_list=train_list)
        train, valid = fit['train_2'], fit['valid_2']
    test = data.read_all(specific_path_list=test_list)
    return {'train': train, 'valid': valid, 'test': test['test_3'], 'test_battery': test['battery_ids'],
            'test_files': [os.path.basename(p) for p in test_list]}


def get_args():
    parser = argparse.ArgumentParser('Gray-box F experiments')
    parser.add_argument('--data', type=str, default='XJTU', choices=list(LOADERS))
    parser.add_argument('--batch', type=str, default=None, choices=XJTU_BATCHES + TJU_BATCHES,
                        help='XJTU batch (default 2C) or TJU batch 0/1/2 (default 0); ignored for HUST and MIT')
    parser.add_argument('--experiments', type=int, default=10, help='number of repeated runs')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--normalization_method', type=str, default='min-max', help='min-max,z-score')
    parser.add_argument('--cycle_norm', type=str, default='global', choices=['global', 'per_battery'],
                        help='global: cycle / cycle_scale for every battery (no lifetime leak); '
                             'per_battery: min-max per battery as in the original paper')
    parser.add_argument('--feature_norm', type=str, default='per_battery', choices=['per_battery', 'train', 'causal', 'dual'],
                        help='per_battery: min-max over each battery\'s whole life (original, leaks the test future); '
                             'train: statistics of the training batteries; causal: change from the battery\'s own '
                             'first observed cycles; dual: train + causal features')
    parser.add_argument('--val_split', type=str, default='sample', choices=['sample', 'battery'],
                        help='sample: random 20%% of training samples (original); battery: held-out training batteries')
    parser.add_argument('--outlier_filter', type=str, default='per_battery', choices=['per_battery', 'none'],
                        help='per_battery: original whole-life 3-sigma filter (also on the label); none')
    parser.add_argument('--seed_offset', type=int, default=0, help='experiment e uses seed seed_offset + e')
    parser.add_argument('--baseline_cycles', type=int, default=10, help='cycles in the causal baseline')
    parser.add_argument('--cycle_scale', type=float, default=None,
                        help='constant for global cycle norm, defaults to the max training cycle index')

    # scheduler related
    parser.add_argument('--epochs', type=int, default=200, help='epoch')
    parser.add_argument('--early_stop', type=int, default=20, help='early stop')
    parser.add_argument('--warmup_epochs', type=int, default=30, help='warmup epoch')
    parser.add_argument('--warmup_lr', type=float, default=0.002, help='warmup lr')
    parser.add_argument('--lr', type=float, default=0.01, help='base lr')
    parser.add_argument('--final_lr', type=float, default=0.0002, help='final lr')
    parser.add_argument('--lr_F', type=float, default=0.001, help='lr of F')

    # model related
    parser.add_argument('--F_type', type=str, default='graybox', choices=['mlp', 'graybox'])
    parser.add_argument('--chemistry', type=str, default=None, choices=['ncm', 'lfp'],
                        help='degradation law, defaults to the chemistry of the dataset')
    parser.add_argument('--knee', type=str, default='power', choices=['power', 'onset'],
                        help='power: k2*s^p; onset: k2*g(s-s0(x))^p with a per-battery knee onset')
    parser.add_argument('--tag', type=str, default=None, help='suffix for the result folder, e.g. nophys')
    parser.add_argument('--p_init', type=float, default=None, help='override the preset initial value of p')
    parser.add_argument('--res_scale', type=float, default=0.1, help='scale of the gray-box residual')
    parser.add_argument('--lambda_r', type=float, default=1.0, help='penalty on the gray-box residual')
    parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F (mlp)')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F (mlp)')

    # loss related
    parser.add_argument('--alpha', type=float, default=0.7, help='loss = l_data + alpha * l_PDE + beta * l_physics')
    parser.add_argument('--beta', type=float, default=0.2, help='loss = l_data + alpha * l_PDE + beta * l_physics')

    parser.add_argument('--log_dir', type=str, default='logging.txt', help='log dir, if None, do not save')
    parser.add_argument('--save_folder', type=str, default='results/graybox', help='root save folder')

    args = parser.parse_args()
    if args.chemistry is None:
        args.chemistry = CHEMISTRY[args.data]
    args.feature_dim = 32 if args.feature_norm == 'dual' else 16
    if args.batch is None:
        args.batch = {'XJTU': '2C', 'TJU': '0'}.get(args.data)
    if args.data == 'XJTU' and args.batch not in XJTU_BATCHES or args.data == 'TJU' and args.batch not in TJU_BATCHES:
        parser.error(f'invalid --batch {args.batch} for {args.data}')
    return args


def main():
    args = get_args()
    root = args.save_folder
    name = f'{args.data}-{args.batch}' if args.data in ('XJTU', 'TJU') else args.data
    for e in range(args.experiments):
        variant = args.F_type
        if args.F_type == 'graybox' and args.knee != 'power':
            variant += f'-{args.knee}'
        if args.F_type == 'graybox' and args.p_init is not None:
            variant += f'-p{args.p_init:g}'
        if args.tag is not None:
            variant += f'-{args.tag}'
        if args.val_split == 'battery':
            variant += '-valbat'
        if args.outlier_filter == 'none':
            variant += '-nofilter'
        save_folder = os.path.join(root, f'{name}-{variant}-c_{args.cycle_norm}-f_{args.feature_norm}', f'Experiment{e + 1}')
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        setattr(args, 'save_folder', save_folder)

        seed = args.seed_offset + e
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        dataloader = load_group(args)
        np.save(os.path.join(save_folder, 'test_battery.npy'), dataloader['test_battery'])
        with open(os.path.join(save_folder, 'test_files.txt'), 'w') as f:
            f.write('\n'.join(dataloader['test_files']))
        pinn = PINN(args)
        pinn.Train(trainloader=dataloader['train'], validloader=dataloader['valid'], testloader=dataloader['test'])
        if args.F_type == 'graybox':
            print(f'[Experiment {e + 1}] physics params: {pinn.dynamical_F.physics_params()}')
        setattr(args, 'save_folder', root)


if __name__ == '__main__':
    main()
