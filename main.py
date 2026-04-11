import argparse
from pathlib import Path

from src.core.config import load_train_config
from src.core.exceptions import ConfigError, ProjectError
from src.core.logging_utils import get_logger
from src.data.data_registry import DATA_REGISTRY
from src.train.torch_trainer import TorchTrainer
from src.utils.seed import set_seed
from src.models.model_class import MODEL_REGISTRY
from src.train.tf_trainer import TFTrainer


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
    if(args.backend != config.backend):
        logger.warning("Backend in your command does not match the backend in the config file. Using Config Backend. CommandLine Backend %s, Config File Backend %s", args.backend, config.backend)
    logger.info("Loaded Config File Successfully")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)

    set_seed(config.seed)

    logger.info("Loading MNIST dataloaders...")

    logger.info("Building Model %s ... ", config.model)

    ModelClass = MODEL_REGISTRY[config.model]
    model = ModelClass(
        num_classes = config.num_classes
    )


    if config.backend == "torch":
        train_loader, val_loader, _ = DATA_REGISTRY[(config.backend, config.dataset)](batch_size=config.batch_size)
        trainer = TorchTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=config.device,
            learning_rate=config.learning_rate,
            output_dir=config.output_dir,
        )
    elif config.backend == "tf":
        train_ds, val_ds, _ = DATA_REGISTRY[(config.backend, config.dataset)](config.batch_size)

        trainer = TFTrainer(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            learning_rate=config.learning_rate,
            output_dir=config.output_dir,
        )
    else:
        raise ValueError("Unknown backend: {config.backend}")
    
    logger.info("Model:\n%s", model)

    logger.info("Start training...")
    trainer.train(epochs=config.epochs)
    logger.info("Training finished.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    match args.command:
        case "train":
            run_train(args)
        case _:
            raise ValueError("Unknown Command: {args.command}")
    # try:
    #     match args.command:
    #         case "train":
    #             run_train(args)
    #         case _:
    #             raise ValueError("Unknown Command: {args.command}")
    # except ProjectError as e:
    #     logger.error("Project Error: %s", e)
    # except Exception as e:
    #     logger.error("Exception: %s", e)
    
if __name__ == "__main__":
    main()

    


