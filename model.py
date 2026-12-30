"""Letter model. Reads one letter from a colour photo of a die.

uv run model.py          check how well it does on boards left out of the training
uv run model.py --final  train on everything, and save boggle_cnn.onnx
"""
import json
import os
import sys
from difflib import SequenceMatcher

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

INPUT_SIZE = 48
LETTERS = [chr(65 + i) for i in range(26)] + ["AN", "ER", "HE", "IN", "TH"]
NUM_CLASSES = len(LETTERS)
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.003
FOLDS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BoggleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for out in [32, 64, 128, 128]:
            layers += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.classify = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * (INPUT_SIZE // 16) ** 2, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        # Even out brightness and tint. This is part of the model so that the web app doesn't have to do it
        mean = x.mean(dim=(2, 3), keepdim=True)
        spread = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True).sqrt()
        return self.classify(self.features((x - mean) / (spread + 0.02)))


def rand(n, low, high):
    return torch.rand(n, 1, 1, 1, device=DEVICE) * (high - low) + low


def blotches(n, cells):
    """Smooth random patches between 0 and 1"""
    noise = torch.rand(n, 1, cells, cells, device=DEVICE)
    return F.interpolate(noise, size=INPUT_SIZE, mode="bicubic", align_corners=False).clamp(0, 1)


def add_glare(x):
    """Light bouncing off the ink turns it gold or silver, often only in places."""
    n = len(x)
    chosen = (rand(n, 0, 1) < 0.5).float()
    x = x * (1 - chosen * rand(n, 0, 0.4))  # leave room for ink that is brighter than the die
    brightness = x.mean(dim=1, keepdim=True)
    edge = INPUT_SIZE // 6
    middle = brightness[:, :, edge:-edge, edge:-edge].flatten(1)
    dark = middle.quantile(0.05, dim=1).view(n, 1, 1, 1)
    light = middle.quantile(0.8, dim=1).view(n, 1, 1, 1)
    ink = torch.sigmoid(((dark + light) / 2 - brightness) / (light - dark + 0.05) * 12)
    axis = torch.linspace(-1, 1, INPUT_SIZE, device=DEVICE)
    distance = (axis.view(1, 1, 1, -1) ** 2 + axis.view(1, 1, -1, 1) ** 2).sqrt()
    ink = ink * (distance < 0.8)
    # The edges of the letter often stay dark
    inside = -F.max_pool2d(-ink, 3, stride=1, padding=1)
    outlined = rand(n, 0, 1)
    ink = inside * outlined + ink * (1 - outlined)

    # Anything from a bit lighter than the ink to much lighter than the die, and from silver to gold
    color = dark + (light - dark) * rand(n, 0.3, 1.7)
    gold = rand(n, 0, 1)
    color = color * torch.cat([1 + 0.1 * gold, 1 - 0.02 * gold, 1 - 0.45 * gold], dim=1)
    patchy = (blotches(n, 5) * 3 - 1 + rand(n, -0.5, 1.5)).clamp(0, 1)
    speckle = 1 - rand(n, 0, 0.5) * torch.rand_like(brightness)
    amount = ink * patchy * speckle * chosen
    return (x * (1 - amount) + color * amount).clamp(0, 1)


def augment(x):
    n = len(x)
    x = add_glare(x)
    # Turn, resize, squash and shift
    angle = torch.randint(0, 4, (n,), device=DEVICE) * (torch.pi / 2) + (torch.rand(n, device=DEVICE) - 0.5) * 0.5
    zoom = torch.rand(n, device=DEVICE) * 0.4 + 0.8
    squash = torch.rand(n, device=DEVICE) * 0.3 + 0.85
    shift = (torch.rand(n, 2, device=DEVICE) - 0.5) * 0.3
    matrix = torch.stack([
        torch.stack([angle.cos() * zoom, -angle.sin() * zoom * squash, shift[:, 0]], dim=1),
        torch.stack([angle.sin() * zoom, angle.cos() * zoom * squash, shift[:, 1]], dim=1),
    ], dim=1)
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # Low resolution or out of focus
    size = int(torch.randint(20, INPUT_SIZE + 1, (1,)))
    small = F.interpolate(x, size=size, mode="area")
    x = F.interpolate(small, size=INPUT_SIZE, mode="bilinear", align_corners=False)
    # Shadows, tint, contrast and noise
    x = x * (1 - rand(n, 0, 0.6) * blotches(n, 3))
    x = x * (torch.rand(n, 3, 1, 1, device=DEVICE) * 0.5 + 0.6)
    x = x.clamp(0, 1) ** rand(n, 0.7, 1.4)
    return (x + torch.randn_like(x) * rand(n, 0, 0.05)).clamp(0, 1)


def find_boards(ids, labels, times):
    """Number each die by the board it was on, so that repeat photos of a board can be kept together.

    Dice from one photo were saved within a second or so. Photos of the same board have similar letters.
    """
    shots = []
    last = 0
    for i, time in zip(ids, times):
        if time - last > 1:
            shots.append([])
        shots[-1].append(i)
        last = time
    boards = []  # one number per shot
    letters = [[labels[i] for i in shot] for shot in shots]
    for n in range(len(shots)):
        board = n
        for m in range(max(0, n - 30), n):
            if SequenceMatcher(None, letters[m], letters[n], autojunk=False).ratio() > 0.5:
                board = boards[m]
        # Small shots are too short to compare, so assume they are the same board as the one before
        if board == n and n and len(letters[n]) < 8:
            board = boards[n - 1]
        boards.append(board)
    return [board for board, shot in zip(boards, shots) for _ in shot]


def load_data():
    with open("labels.json") as f:
        labels = json.load(f)
    paths = {i: f"images/{i}_raw.png" for i in labels}
    ids = sorted(labels, key=lambda i: os.path.getmtime(paths[i]))

    boards = find_boards(ids, labels, [os.path.getmtime(paths[i]) for i in ids])

    def load(path):
        return pil_to_tensor(Image.open(path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)) / 255

    photos = torch.stack([load(paths[i]) for i in ids])
    targets = torch.tensor([LETTERS.index(labels[i].upper()) for i in ids])
    return ids, torch.tensor(boards), photos.to(DEVICE), targets.to(DEVICE)


def train(x, y):
    net = BoggleCNN().to(DEVICE)
    steps = EPOCHS * (len(x) // BATCH_SIZE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    # Show rare letters more often, but not as often as common ones
    weights = torch.bincount(y, minlength=NUM_CLASSES)[y].float() ** -0.5
    net.train()
    for _ in range(EPOCHS):
        order = torch.multinomial(weights, len(x), replacement=True)
        for batch in order.split(BATCH_SIZE)[: len(x) // BATCH_SIZE]:
            loss = F.cross_entropy(net(augment(x[batch])), y[batch], label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(batch).softmax(1) for batch in x.split(256)])


def check():
    """Train five times, each time testing on boards left out of the training."""
    ids, boards, photos, targets = load_data()
    print(f"{len(ids)} dice on {len(boards.unique())} different boards")
    probs = torch.zeros(len(ids), NUM_CLASSES, device=DEVICE)
    folds = torch.randperm(int(boards.max()) + 1, generator=torch.Generator().manual_seed(0))[boards] % FOLDS
    folds = folds.to(DEVICE)
    for fold in range(FOLDS):
        test = folds == fold
        probs[test] = predict(train(photos[~test], targets[~test]), photos[test])
        right = (probs[test].argmax(1) == targets[test]).float().mean()
        print(f"fold {fold}: {right:.2%} of {int(test.sum())}", flush=True)
    guesses = probs.argmax(1)
    for i in (guesses != targets).nonzero().flatten().tolist():
        print(f"{ids[i]}: {LETTERS[targets[i]]} read as {LETTERS[guesses[i]]}, {probs[i].max():.0%} sure")
    print(f"{(guesses == targets).float().mean():.2%} right")


def final():
    _, _, photos, targets = load_data()
    net = train(photos, targets).cpu()
    torch.save(net.state_dict(), "boggle_cnn.pth")
    torch.onnx.export(net, (torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE),), "boggle_cnn.onnx",
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                      opset_version=13)
    print("Saved boggle_cnn.onnx")


if __name__ == "__main__":
    torch.manual_seed(0)
    final() if "--final" in sys.argv else check()
