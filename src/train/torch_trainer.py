from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.core.logging_utils import get_logger


logger = get_logger("torch_trainer")


class TorchTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str,
        learning_rate: float,
        output_dir: str,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(self, epochs: int) -> None:
        best_val_acc = 0.0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._train_one_epoch()
            val_loss, val_acc = self._evaluate(self.val_loader)

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f",
                epoch,
                epochs,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_checkpoint("best_model.pt")
                logger.info("Saved new best model with val_acc=%.4f", val_acc)

    def _train_one_epoch(self) -> tuple[float, float]:
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(inputs)
            loss = self.criterion(logits, targets)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == targets).sum().item()
            total_samples += inputs.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        return avg_loss, avg_acc

    @torch.no_grad()
    def _evaluate(self, dataloader: DataLoader) -> tuple[float, float]:
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for inputs, targets in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            logits = self.model(inputs)
            loss = self.criterion(logits, targets)

            total_loss += loss.item() * inputs.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == targets).sum().item()
            total_samples += inputs.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        return avg_loss, avg_acc

    def save_checkpoint(self, filename: str) -> None:
        checkpoint_path = self.output_dir / filename
        torch.save(self.model.state_dict(), checkpoint_path)