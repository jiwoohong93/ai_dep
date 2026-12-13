import argparse
import random
from trainer import Runner

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='IITP 2026 credit scoring evaluation')    
    parser.add_argument('--dataset', type=str, default='German')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=800)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--reg', type=float, default=0.4)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    print('[Info] model learning...')
    random.seed(args.seed)
    Runner(args)