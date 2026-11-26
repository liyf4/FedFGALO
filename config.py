
import argparse


def args_parser(argv=None):
    parser = argparse.ArgumentParser(description="FedFGALO (manuscript implementation)")
    parser.add_argument('--dataset', choices=('mnist', 'fashion-mnist', 'cifar'), default='fashion-mnist')
    parser.add_argument('--sampling', choices=('iid', 'noniid_one', 'noniid_two', 'dirichlet'), default='iid')
    parser.add_argument('--model', choices=('cnn', 'mlp'), default='cnn')
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--gpu', type=int, default=0, help='-1 selects CPU')
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--num_users', type=int, default=100)
    parser.add_argument('--local_ep', type=int, default=10)
    parser.add_argument('--local_bs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--bs', type=int, default=20, help='scoring and official test batch size')
    parser.add_argument('--classwise', type=int, default=100, help='refinement examples per class')
    parser.add_argument('--score_fraction', type=float, default=0.1, help='fraction of remaining training examples')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.5)
    parser.add_argument('--neighbors', type=int, default=5)
    parser.add_argument('--top_m', type=int, default=10)
    parser.add_argument('--beta_init', type=float, default=0.9)
    parser.add_argument('--beta_min', type=float, default=0.2)
    parser.add_argument('--beta_decay', type=float, default=0.98)
    parser.add_argument('--fogd_alpha', type=float, default=0.8, help='client correction order')
    parser.add_argument('--fogd_hist', type=int, default=5)
    parser.add_argument('--fogd_beta', type=float, default=0.1, help='client correction strength')
    parser.add_argument('--server_ep', type=int, default=10)
    parser.add_argument('--server_bs', type=int, default=40)
    parser.add_argument('--server_lr', type=float, default=0.002)
    parser.add_argument('--server_alpha', type=float, default=1.2)
    parser.add_argument('--server_hist', type=int, default=5)
    parser.add_argument('--server_beta', type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0 < args.score_fraction < 1:
        parser.error('--score_fraction must be between 0 and 1')
    if not 0 <= args.beta_min <= args.beta_init <= 1 or not 0 < args.beta_decay < 1:
        parser.error('guidance coefficients must satisfy 0 <= beta_min <= beta_init <= 1 and 0 < beta_decay < 1')
    for name in ('rounds', 'num_users', 'local_ep', 'local_bs', 'bs', 'classwise',
                 'neighbors', 'top_m', 'server_bs', 'fogd_hist', 'server_hist'):
        if getattr(args, name) < 1:
            parser.error(f'--{name} must be positive')
    if args.server_ep < 0 or args.top_m > args.num_users or args.neighbors >= args.num_users:
        parser.error('server_ep must be nonnegative, top_m <= num_users and neighbors < num_users')
    return args
