import argparse
from pprint import pprint

from src.core.config import load_train_config
from src.core.exceptions import ProjectError
from src.core.logging_utils import get_logger

logger = get_logger('main')

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description = "Dual Backend Mini Trainer"
    )
    subparsers = parser.add_subparsers(dest = "command", required = True)
    train_parser = subparsers.add_parser("train", help = "Run Training")
    train_parser.add_argument(
        "--backend",
        type = str,
        required = True,
        choices = ["torch", "tf"]
        )
    train_parser.add_argument(
        "--config",
        type = str,
        required = True,
    )
    return parser

def run_train(args: argparse.Namespace) ->None:
    config = load_train_config(args.config)
    


