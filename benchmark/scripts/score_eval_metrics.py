"""Re-score an exported trajectory into a separate output directory."""
import argparse
import json
from pathlib import Path
from pamm.evaluation_metrics import evaluate_export, parse_weights
from pamm.evaluation_reference import DEFAULT_SPL_CACHE


def add_metric_arguments(parser):
    parser.add_argument('--spl', action='store_true', help='compute complete-task SPL using a 2-D base reference')
    parser.add_argument('--ne', action='store_true', help='compute navigation endpoint error (geometry search)')
    parser.add_argument('--spl-cache', type=Path, default=DEFAULT_SPL_CACHE, help='persistent complete-task SPL references')
    parser.add_argument('--metric-weights', type=parse_weights, help='optional F,C,G,S weights, e.g. 1,0,0,0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    add_metric_arguments(parser)
    args = parser.parse_args()
    result = evaluate_export(args.trajectory, args.out, weights=args.metric_weights, spl=args.spl, ne=args.ne,
                             spl_cache=args.spl_cache)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
