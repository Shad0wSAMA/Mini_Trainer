from src.data.mnist_torch import get_mnist_dataloaders
from src.data.mnist_tf import get_mnist_datasets
from src.data.cifar10_torch import get_cifar10_dataloaders
from src.data.cifar10_tf import get_cifar10_datasets


DATA_REGISTRY = {
    ("torch","mnist"): get_mnist_dataloaders,
    ("tf","mnist"): get_mnist_datasets,
    ("torch","cifar10"): get_cifar10_dataloaders,
    ("tf","cifar10"): get_cifar10_datasets,
}