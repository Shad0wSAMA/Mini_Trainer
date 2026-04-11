from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def get_cifar10_dataloaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    full_train_dataset = datasets.CIFAR10(
        root = "data",
        train = True,
        download = True,
        transform = transform
    ) 

    test_dataset = datasets.CIFAR10(
        root = "data",
        train = False,
        download = True,
        transform = transform
    )

    train_size = 55000
    val_size = 5000

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader

    


