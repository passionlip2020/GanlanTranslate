"""Palette and antialiased Pillow artwork for the floating subtitle HUD."""

from functools import lru_cache
from math import cos, pi, sin

from PIL import Image, ImageDraw


SHELL = (13, 18, 26, 255)
CARD = (21, 28, 40, 255)
CONTROL = (32, 42, 56, 255)
EDGE = (61, 74, 91, 255)
SLATE = (148, 163, 184, 255)
WHITE = (248, 250, 252, 255)
SKY = (56, 189, 248, 255)
MINT = (52, 211, 153, 255)
REVERSE = (125, 211, 176, 255)
AMBER = (251, 191, 36, 255)
CORAL = (248, 113, 113, 255)
STROKE = (8, 12, 18, 230)
SELECTED = (23, 62, 53, 255)


@lru_cache(maxsize=128)
def _icon_mask(name, size):
    # A 24-unit drawing grid. Downsample the coverage mask, then tint at paint time.
    mask = Image.new('L', (96, 96))
    d = ImageDraw.Draw(mask)

    def points(values):
        return tuple(round(v * 4) for v in values)

    def line(*values):
        d.line(points(values), fill=255, width=8, joint='curve')

    def rect(box, radius=2):
        d.rounded_rectangle(points(box), radius=4 * radius, outline=255, width=8)

    if name == 'gear':
        vertices = []
        for i in range(8):
            for offset, radius in ((-0.5, 8), (-0.27, 8), (-0.18, 10.5), (0.18, 10.5), (0.27, 8)):
                angle = (i + offset) * pi / 4
                vertices.append(points((12 + cos(angle) * radius, 12 + sin(angle) * radius)))
        d.polygon(vertices, fill=255)
        d.ellipse(points((8, 8, 16, 16)), fill=0)
    elif name in ('lock', 'unlock'):
        left = 7 if name == 'lock' else 10
        d.arc(points((left, 2, left + 10, 14)), 180, 360, fill=255, width=8)
        line(left + 0.8, 7, left + 0.8, 11)
        if name == 'lock':
            line(16, 7, 16, 11)
        rect((4, 10, 20, 22))
        line(12, 14, 12, 18)
    elif name == 'hide':
        line(4, 17, 20, 17)
    elif name == 'expand':
        line(8, 3, 3, 3, 3, 8)
        line(16, 21, 21, 21, 21, 16)
        line(3, 3, 10, 10)
        line(21, 21, 14, 14)
    elif name == 'mic':
        rect((8, 2, 16, 15), 4)
        d.arc(points((4, 4, 20, 19)), 0, 180, fill=255, width=8)
        line(12, 18, 12, 22)
        line(8, 22, 16, 22)
    elif name == 'keyboard':
        rect((1, 4, 23, 20))
        for y in (8, 12):
            for x in (5, 9, 13, 17):
                d.rectangle(points((x, y, x + 1.5, y + 1.5)), fill=255)
        line(7, 17, 17, 17)
    elif name == 'check':
        line(3, 12, 9, 18, 21, 5)
    elif name == 'left':
        line(15, 4, 7, 12, 15, 20)
    elif name == 'right':
        line(9, 4, 17, 12, 9, 20)
    elif name == 'down':
        line(4, 8, 12, 16, 20, 8)
    elif name == 'arrow':
        line(2, 12, 21, 12)
        line(14, 5, 21, 12, 14, 19)
    return mask.resize((size, size), Image.Resampling.LANCZOS)


def icon(draw, center, name, size, color):
    x, y = center
    draw.bitmap((round(x - size / 2), round(y - size / 2)), _icon_mask(name, size), fill=color)


@lru_cache(maxsize=4)
def switch(active, enabled):
    image = Image.new('RGBA', (184, 100))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((2, 2, 181, 97), radius=48, fill=(31, 122, 86) if active else (63, 76, 94))
    x = 96 if active else 12
    d.ellipse((x, 12, x + 74, 86), fill=WHITE if enabled else SLATE)
    return image.resize((46, 25), Image.Resampling.LANCZOS)


@lru_cache(maxsize=2)
def cursor(highlight):
    image = Image.new('RGBA', (128, 128))
    d = ImageDraw.Draw(image)
    d.ellipse((6, 6, 121, 121), fill=SHELL, outline=WHITE, width=5)
    d.ellipse((20, 20, 107, 107), outline=MINT if highlight else SKY, width=11)
    d.ellipse((52, 52, 75, 75), fill=WHITE)
    return image.resize((32, 32), Image.Resampling.LANCZOS)
