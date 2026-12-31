"""Dice finder. Marks the middle of the top of each die in a photo of a whole board.

uv run finder.py    draw boards to train on, train, and save dice_finder.onnx

There aren't enough photos of whole boards to train on, so this draws its own: 3D dice in a tray, seen from
any angle, with photos of real dice from images/ on their faces. The colours and light are far more varied than
in real life, so that it doesn't rely on them.
"""
import json
import math
import random
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT = 480, 640  # boards are drawn at this size, and then shrunk to half of it
BOARDS = 16000
EPOCHS = 14
BATCH_SIZE = 32
LEARNING_RATE = 0.004
FACE = 84  # pixels across a photo of a die
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---- Drawing boards ----

def random_color():
    return tuple(random.randrange(256) for _ in range(3))


def shade(color, amount):
    return tuple(int(np.clip(c * amount, 0, 255)) for c in color)


def draw_background():
    base = random.choice([(150, 105, 65), (185, 140, 95), (60, 58, 56), (225, 222, 215), (140, 140, 145),
                          (110, 100, 95), (40, 40, 45), random_color()])
    image = Image.new("RGB", (WIDTH, HEIGHT), base)
    draw = ImageDraw.Draw(image)
    if random.random() < 0.5:  # planks
        angle = random.uniform(0, math.pi)
        dx, dy = math.cos(angle), math.sin(angle)
        plank = random.randint(25, 90)
        for i in range(-20, 20):
            x, y = WIDTH / 2 - dy * i * plank, HEIGHT / 2 + dx * i * plank
            color = shade(base, random.gauss(1, 0.15))
            draw.polygon([(x - 900 * dx, y - 900 * dy), (x + 900 * dx, y + 900 * dy),
                          (x + 900 * dx - dy * plank, y + 900 * dy + dx * plank),
                          (x - 900 * dx - dy * plank, y - 900 * dy + dx * plank)], fill=color, outline=shade(color, 0.5))
    for _ in range(random.randint(0, 12)):  # clutter
        x, y = random.randint(-50, WIDTH), random.randint(-50, HEIGHT)
        box = (x, y, x + random.randint(8, 200), y + random.randint(8, 160))
        color = random.choice([random_color(), (235, 235, 235), (20, 20, 20)])
        random.choice([draw.rectangle, draw.ellipse])(box, fill=color, outline=random.choice([None, (0, 0, 0)]))
    pixels = np.array(image).astype(float)
    for _ in range(2):  # texture
        size = (random.randint(3, HEIGHT // 3), random.randint(3, WIDTH // 3))
        noise = Image.fromarray(np.random.normal(0, 1, size).astype("float32")).resize((WIDTH, HEIGHT), Image.BICUBIC)
        pixels += np.array(noise)[..., None] * random.uniform(2, 16)
    return Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))


def perspective(corners):
    """The numbers that PIL needs to stretch a photo of a face onto these four corners."""
    rows, values = [], []
    for (x, y), (u, v) in zip(corners, [(0, 0), (FACE, 0), (FACE, FACE), (0, FACE)]):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float))


def draw_face(image, corners, mask, color):
    """Put a random photo of a die on one face, in this color."""
    left, top = (int(min(axis)) - 1 for axis in zip(*corners))
    right, bottom = (int(max(axis)) + 2 for axis in zip(*corners))
    if right < 0 or bottom < 0 or left > WIDTH or top > HEIGHT or right - left > 300:
        return
    photo = Image.open(random.choice(PHOTOS)).convert("RGB").resize((FACE, FACE))
    trim = random.randint(8, 14)
    photo = photo.crop((trim, trim, FACE - trim, FACE - trim)).resize((FACE, FACE))
    pixels = np.array(photo).astype(float)
    pixels = np.clip(pixels / max(40, np.percentile(pixels.max(axis=2), 85)), 0, 1.1)
    if random.random() < 0.15:  # glare
        pixels = 1 - (1 - pixels) * random.uniform(-0.25, 0.5)
    pixels = np.rot90(pixels, random.randrange(4)) * color
    try:
        numbers = perspective([(x - left, y - top) for x, y in corners])
    except np.linalg.LinAlgError:
        return  # seen exactly edge on
    size = (right - left, bottom - top)
    face = Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")).transform(size, Image.PERSPECTIVE, numbers, Image.BILINEAR)
    image.paste(face, (left, top), mask.transform(size, Image.PERSPECTIVE, numbers, Image.BILINEAR))


def rounded_mask(box, radius):
    mask = Image.new("L", (FACE, FACE), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius, fill=255)
    return mask


def draw_board(seed):
    """Returns the pixels of a random photo, and where the middles of the tops of the dice are (up to 25)."""
    random.seed(seed)
    np.random.seed(seed)
    image = draw_background()
    draw = ImageDraw.Draw(image)

    # Everything is measured in dice. x and y are across the board, and z is up.
    n = random.choice([4, 5])
    pitch = random.uniform(1.06, 1.3)
    half = n * pitch / 2
    # Low angles are the hardest, so show more of them
    tilt = math.radians(random.choice([random.uniform(0, 70), random.uniform(45, 74)]))
    turn = random.uniform(-math.pi, math.pi)
    zoom = random.uniform(480, 700)
    away = zoom * 2 * half / random.uniform(150, 400)
    middle = WIDTH / 2 + random.uniform(-90, 90), HEIGHT / 2 + random.uniform(-150, 150)

    def project(x, y, z):
        across = x * math.cos(turn) - y * math.sin(turn)
        near = x * math.sin(turn) + y * math.cos(turn)
        depth = away - near * math.sin(tilt) - z * math.cos(tilt)
        return (middle[0] + zoom * across / depth,
                middle[1] + zoom * (near * math.cos(tilt) - z * math.sin(tilt)) / depth)

    def facing(nx, ny):
        """Can the camera see the side of something that points this way?"""
        return nx * math.sin(turn) + ny * math.cos(turn) > 0.03

    def square(size, z):
        return [project(x, y, z) for x, y in [(-size, -size), (size, -size), (size, size), (-size, size)]]

    tops = []
    if random.random() > 0.06:  # sometimes there's no board
        tray = random.choice([(235, 100, 25), (245, 130, 30), (210, 80, 20), (30, 70, 170), (40, 40, 45), random_color()])
        inner = half + random.uniform(0.1, 0.6)
        outer = inner + random.uniform(0.05, 0.35)
        rim = random.uniform(0, 0.6)
        draw.polygon(square(outer, rim), fill=tray)
        draw.polygon(square(inner, rim), fill=shade(tray, 0.8))
        draw.polygon(square(inner, 0), fill=shade(tray, random.uniform(0.6, 1)))

        white = np.array([random.uniform(0.88, 1), random.uniform(0.92, 1), random.uniform(0.85, 1)]) * random.uniform(170, 250)
        light = {side: random.uniform(0.55, 1.3) for side in [(0, 1), (1, 0), (0, -1), (-1, 0)]}
        top = random.uniform(0.6, 0.95)
        radius = random.randint(14, 40)
        top_mask = rounded_mask((1, 1, 82, 82), radius)
        side_mask = rounded_mask((3, 2, 80, 82), radius // 2)

        dice = [((col + 0.5) * pitch - half + random.uniform(-0.05, 0.05), (row + 0.5) * pitch - half + random.uniform(-0.05, 0.05))
                for row in range(n) for col in range(n)]
        # Furthest first, so that near dice cover the ones behind
        for x, y in sorted(dice, key=lambda die: die[0] * math.sin(turn) + die[1] * math.cos(turn)):
            twist = random.uniform(-0.1, 0.1)

            def corner(dx, dy, z):
                return project(x + dx * math.cos(twist) - dy * math.sin(twist), y + dx * math.sin(twist) + dy * math.cos(twist), z)

            for (nx, ny), brightness in light.items():
                if not facing(nx, ny):
                    continue
                a = (nx * 0.5 - ny * 0.5, ny * 0.5 + nx * 0.5)
                b = (nx * 0.5 + ny * 0.5, ny * 0.5 - nx * 0.5)
                draw.polygon([corner(*a, top - 0.03), corner(*b, top - 0.03), corner(*b, top - 0.94), corner(*a, top - 0.94)],
                             fill=shade(white, brightness * 0.9))
                draw_face(image, [corner(*a, top - 0.04), corner(*b, top - 0.04), corner(*b, top - 1), corner(*a, top - 1)],
                          side_mask, white * brightness)
            if radius < 30:
                draw.polygon([corner(dx, dy, top) for dx, dy in [(-0.45, -0.45), (0.45, -0.45), (0.45, 0.45), (-0.45, 0.45)]],
                             fill=shade(white, 0.97))
            draw_face(image, [corner(dx, dy, top) for dx, dy in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]], top_mask, white)
            tops.append(project(x, y, top))

        # The near walls of the tray hide the bottoms of the dice
        for nx, ny in light:
            if not facing(nx, ny):
                continue
            a, b = (nx - ny, ny + nx), (nx + ny, ny - nx)
            wall = lambda size, z, ends: [project(ex * size, ey * size, z) for ex, ey in ends]
            draw.polygon(wall(inner, rim, [a, b]) + wall(outer, rim, [b, a]), fill=shade(tray, 1.1))
            draw.polygon(wall(outer, rim, [a, b]) + wall(outer, -0.3, [b, a]), fill=shade(tray, 0.85))

    # Uneven light, tint, blur and noise
    pixels = np.array(image).astype("float32")
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    angle = random.uniform(0, 2 * math.pi)
    across = ((xs - WIDTH / 2) * math.cos(angle) + (ys - HEIGHT / 2) * math.sin(angle)) / 500 + 0.5
    darkest = random.uniform(0.35, 1)
    pixels *= (darkest + (1 - darkest) * np.clip(across, 0, 1))[..., None]
    pixels *= random.uniform(0.6, 1.15) * np.random.uniform(0.85, 1.12, 3)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))
    image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 2))).resize((WIDTH // 2, HEIGHT // 2), Image.BILINEAR)
    pixels = np.array(image) + np.random.normal(0, random.uniform(0, 6), (HEIGHT // 2, WIDTH // 2, 3))
    points = np.full((25, 2), -999, "float32")
    if tops:
        points[:len(tops)] = np.array(tops) / 2
    return np.clip(pixels, 0, 255).astype("uint8"), points


# ---- The model ----

def conv(channels, out, stride=1):
    return nn.Sequential(nn.Conv2d(channels, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU())


class DiceFinder(nn.Module):
    """Shrinks the photo in steps to see the whole board, then grows it back to say exactly where the dice are.

    Returns a map half the size of the photo, which is highest at the middle of the top of each die.
    """

    def __init__(self):
        super().__init__()
        self.shrink2 = nn.Sequential(conv(3, 16, 2), conv(16, 16))
        self.shrink4 = nn.Sequential(conv(16, 32, 2), conv(32, 32))
        self.shrink8 = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.shrink16 = nn.Sequential(conv(48, 64, 2), conv(64, 64), conv(64, 64))
        self.grow8 = conv(64 + 48, 48)
        self.grow4 = conv(48 + 32, 32)
        self.grow2 = conv(32 + 16, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        # Even out brightness, like the letter model does
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        spread = ((x - mean) ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        half = self.shrink2((x - mean) / (spread + 0.05))
        quarter = self.shrink4(half)
        eighth = self.shrink8(quarter)
        x = self.shrink16(eighth)
        for grow, same_size in [(self.grow8, eighth), (self.grow4, quarter), (self.grow2, half)]:
            x = grow(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), same_size], dim=1))
        return self.out(x)


def make_target(points):
    """What the map should look like: a small round bump on each point."""
    ys = torch.arange(HEIGHT // 4, device=DEVICE).view(-1, 1) * 2 + 0.5
    xs = torch.arange(WIDTH // 4, device=DEVICE).view(1, -1) * 2 + 0.5
    distance = (xs - points[:, :, 0, None, None]) ** 2 + (ys - points[:, :, 1, None, None]) ** 2
    return torch.exp(-distance / 8).amax(dim=1, keepdim=True)


def train(photos, points):
    net = DiceFinder().to(DEVICE)
    steps = len(photos) // BATCH_SIZE
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=EPOCHS * steps)
    for epoch in range(EPOCHS):
        total = 0
        for batch in torch.randperm(len(photos))[: steps * BATCH_SIZE].split(BATCH_SIZE):
            x = photos[batch].to(DEVICE).float() / 255
            middles = points[batch].to(DEVICE)
            if random.random() < 0.5:
                x = x.flip(3)
                middles = torch.stack([WIDTH // 2 - 1 - middles[..., 0], middles[..., 1]], dim=-1)
            tint = torch.rand(BATCH_SIZE, 3, 1, 1, device=DEVICE) * 0.4 + 0.8
            x = (x * tint).clamp(0, 1) ** (torch.rand(BATCH_SIZE, 1, 1, 1, device=DEVICE) * 0.8 + 0.6)
            target = make_target(middles)
            with torch.autocast(DEVICE):
                out = net(x)
            out = out.float()
            # Nearly all of the map is empty, so count the dice, and anything it gets wrong, for more
            weight = (target + 0.02) * ((target - out.sigmoid()).abs() + 0.05)
            loss = (F.binary_cross_entropy_with_logits(out, target, reduction="none") * weight).sum() / BATCH_SIZE
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        print(f"epoch {epoch + 1} of {EPOCHS}: loss {total / steps:.2f}", flush=True)
    return net.eval()


def save(net):
    net = nn.Sequential(net, nn.Sigmoid()).cpu().eval()
    torch.onnx.export(net, (torch.rand(1, 3, HEIGHT // 2, WIDTH // 2),), "dice_finder.onnx",
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "half_height", 3: "half_width"}},
                      opset_version=13, dynamo=False)
    print("Saved dice_finder.onnx")


with open("labels.json") as f:
    PHOTOS = [f"images/{i}_raw.png" for i in json.load(f)]  # labelled ones are known to be dice

if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    torch.set_num_threads(4)
    print(f"Drawing {BOARDS} boards")
    with Pool() as pool:
        boards = pool.map(draw_board, range(BOARDS), chunksize=16)
    photos = torch.from_numpy(np.stack([pixels for pixels, _ in boards])).permute(0, 3, 1, 2)
    points = torch.from_numpy(np.stack([points for _, points in boards]))
    del boards
    save(train(photos, points))
