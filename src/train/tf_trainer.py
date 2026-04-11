import tensorflow as tf
from pathlib import Path

from src.core.logging_utils import get_logger

logger = get_logger("tf_trainer")


class TFTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        learning_rate,
        output_dir,
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds

        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        )

        self.optimizer = tf.keras.optimizers.Adam(learning_rate)

        self.train_acc = tf.keras.metrics.SparseCategoricalAccuracy()
        self.val_acc = tf.keras.metrics.SparseCategoricalAccuracy()

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(self, epochs: int):
        best_val_acc = 0.0

        for epoch in range(1, epochs + 1):
            train_loss = self._train_one_epoch()
            val_loss, val_acc = self._evaluate()

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f",
                epoch,
                epochs,
                train_loss,
                self.train_acc.result().numpy(),
                val_loss,
                val_acc,
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.model.save_weights(self.output_dir / "best_model.weights.h5")
                logger.info("Saved best model")

            self.train_acc.reset_state()
            self.val_acc.reset_state()

    def _train_one_epoch(self):
        total_loss = 0.0
        total_samples = 0

        for x, y in self.train_ds:
            with tf.GradientTape() as tape:
                logits = self.model(x, training=True)
                loss = self.loss_fn(y, logits)

            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(
                zip(grads, self.model.trainable_variables)
            )

            self.train_acc.update_state(y, logits)

            batch_size = int(tf.shape(x)[0].numpy())
            total_loss += float(loss.numpy()) * batch_size
            total_samples += batch_size

        return total_loss / total_samples

    def _evaluate(self):
        total_loss = 0.0
        total_samples = 0

        for x, y in self.val_ds:
            logits = self.model(x, training=False)
            loss = self.loss_fn(y, logits)

            self.val_acc.update_state(y, logits)

            batch_size = int(tf.shape(x)[0].numpy())
            total_loss += float(loss.numpy()) * batch_size
            total_samples += batch_size

        return total_loss / total_samples, self.val_acc.result().numpy()