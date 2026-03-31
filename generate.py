import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

# =========================
# НАСТРОЙКИ
# =========================
OUT_DIR = Path("output_images1")
OUT_DIR.mkdir(exist_ok=True)

IMG_W, IMG_H = 1200, 800
N_IMAGES = 120


# =========================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =========================
def get_font(size=28):
    try:
        return ImageFont.truetype("arial.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def pencil_color(base=55, jitter=20):
    v = max(25, min(140, base + random.randint(-jitter, jitter)))
    return (v, v, v)


def ipt(p):
    return (int(round(p[0])), int(round(p[1])))


def draw_sketch_line(draw, p1, p2, color=None, width=3, wobble=1.8, steps=30, gap_prob=0.04):
    if color is None:
        color = pencil_color()

    x1, y1 = p1
    x2, y2 = p2

    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = x1 + (x2 - x1) * t
        y = y1 + (y2 - y1) * t
        x += random.uniform(-wobble, wobble)
        y += random.uniform(-wobble, wobble)
        pts.append((x, y))

    for i in range(len(pts) - 1):
        if random.random() < gap_prob:
            continue
        w = max(1, width + random.randint(-1, 1))
        draw.line([ipt(pts[i]), ipt(pts[i + 1])], fill=color, width=w)


def draw_polyline(draw, points, color=None, width=3, hand=False, closed=False):
    if color is None:
        color = pencil_color()

    pts = list(points)
    if closed:
        pts.append(points[0])

    for i in range(len(pts) - 1):
        if hand:
            draw_sketch_line(draw, pts[i], pts[i + 1], color=color, width=width, wobble=1.8, steps=28)
        else:
            draw.line([ipt(pts[i]), ipt(pts[i + 1])], fill=color, width=width)


def draw_box(draw, x, y, w, h, depth_x=30, depth_y=-15, color=None, width=3, hand=False):
    if color is None:
        color = pencil_color()

    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    draw_polyline(draw, front, color=color, width=width, hand=hand, closed=True)

    top = [(x, y), (x + w, y), (x + w + depth_x, y + depth_y), (x + depth_x, y + depth_y)]
    draw_polyline(draw, top, color=color, width=width - 1, hand=hand, closed=True)

    side = [
        (x + w, y),
        (x + w + depth_x, y + depth_y),
        (x + w + depth_x, y + h + depth_y),
        (x + w, y + h),
    ]
    draw_polyline(draw, side, color=color, width=width - 1, hand=hand, closed=True)


def draw_dimension(draw, p1, p2, label, offset=30, color=None, hand=False, font=None):
    if color is None:
        color = pencil_color()
    if font is None:
        font = get_font(24)

    x1, y1 = p1
    x2, y2 = p2
    horizontal = abs(x2 - x1) >= abs(y2 - y1)

    if horizontal:
        yy = y1 + offset

        if hand:
            draw_sketch_line(draw, (x1, y1), (x1, yy), color=color, width=2, wobble=0.8, steps=12, gap_prob=0.02)
            draw_sketch_line(draw, (x2, y2), (x2, yy), color=color, width=2, wobble=0.8, steps=12, gap_prob=0.02)
            draw_sketch_line(draw, (x1, yy), (x2, yy), color=color, width=2, wobble=0.8, steps=16, gap_prob=0.02)
        else:
            draw.line([ipt((x1, y1)), ipt((x1, yy))], fill=color, width=2)
            draw.line([ipt((x2, y2)), ipt((x2, yy))], fill=color, width=2)
            draw.line([ipt((x1, yy)), ipt((x2, yy))], fill=color, width=2)

        arrow = 8
        draw.line([ipt((x1, yy)), ipt((x1 + arrow, yy - arrow / 2))], fill=color, width=2)
        draw.line([ipt((x1, yy)), ipt((x1 + arrow, yy + arrow / 2))], fill=color, width=2)
        draw.line([ipt((x2, yy)), ipt((x2 - arrow, yy - arrow / 2))], fill=color, width=2)
        draw.line([ipt((x2, yy)), ipt((x2 - arrow, yy + arrow / 2))], fill=color, width=2)

        tx = int((x1 + x2) / 2) - 18
        ty = yy - 35
        draw.text((tx, ty), str(label), fill=color, font=font)

    else:
        xx = x1 + offset

        if hand:
            draw_sketch_line(draw, (x1, y1), (xx, y1), color=color, width=2, wobble=0.8, steps=12, gap_prob=0.02)
            draw_sketch_line(draw, (x2, y2), (xx, y2), color=color, width=2, wobble=0.8, steps=12, gap_prob=0.02)
            draw_sketch_line(draw, (xx, y1), (xx, y2), color=color, width=2, wobble=0.8, steps=16, gap_prob=0.02)
        else:
            draw.line([ipt((x1, y1)), ipt((xx, y1))], fill=color, width=2)
            draw.line([ipt((x2, y2)), ipt((xx, y2))], fill=color, width=2)
            draw.line([ipt((xx, y1)), ipt((xx, y2))], fill=color, width=2)

        arrow = 8
        draw.line([ipt((xx, y1)), ipt((xx - arrow / 2, y1 + arrow))], fill=color, width=2)
        draw.line([ipt((xx, y1)), ipt((xx + arrow / 2, y1 + arrow))], fill=color, width=2)
        draw.line([ipt((xx, y2)), ipt((xx - arrow / 2, y2 - arrow))], fill=color, width=2)
        draw.line([ipt((xx, y2)), ipt((xx + arrow / 2, y2 - arrow))], fill=color, width=2)

        tx = xx + 10
        ty = int((y1 + y2) / 2) - 15
        draw.text((tx, ty), str(label), fill=color, font=font)


def add_paper_texture(img):
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape[:2]

    base = np.random.normal(0, 4.5, (h, w)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), sigmaX=10, sigmaY=10)
    arr += base[..., None]

    arr += np.random.normal(0, 1.8, arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def rotate_image(img, max_angle=4):
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, expand=False, fillcolor=(245, 245, 245))


def perspective_warp(img, max_shift=16):
    arr = np.array(img)
    h, w = arr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [random.randint(0, max_shift), random.randint(0, max_shift)],
        [w - random.randint(0, max_shift), random.randint(0, max_shift)],
        [w - random.randint(0, max_shift), h - random.randint(0, max_shift)],
        [random.randint(0, max_shift), h - random.randint(0, max_shift)],
    ])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, m, (w, h), borderValue=(245, 245, 245))
    return Image.fromarray(warped)


def pencil_finish(img):
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.88, 1.04))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.96, 1.02))
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.15, 0.6)))
    img = img.convert("L").convert("RGB")
    return img


# =========================
# ШАБЛОНЫ ЧЕРТЕЖЕЙ
# =========================
def add_realistic_dimensions(draw, font, x, y, w, h, depth_x, depth_y, hand=True):
    color = pencil_color()
    draw_dimension(draw, (x, y + h), (x + w, y + h), random.choice([600, 700, 800, 900, 1200]), offset=42, color=color, hand=hand, font=font)
    draw_dimension(draw, (x + w + 20, y), (x + w + 20, y + h), random.choice([230, 300, 410, 508]), offset=52, color=color, hand=hand, font=font)
    draw_dimension(draw, (x, y), (x + depth_x, y + depth_y), random.choice([170, 200, 250]), offset=-38, color=color, hand=hand, font=font)


def template_single_shelf(draw, font, hand=True):
    color = pencil_color()

    x = random.randint(150, 220)
    y = random.randint(250, 340)
    w = random.randint(700, 960)
    h = random.randint(170, 250)
    dx = random.randint(15, 38)
    dy = random.randint(-24, -10)

    draw_box(draw, x, y, w, h, depth_x=dx, depth_y=dy, color=color, width=4, hand=hand)

    n = random.choice([2, 3, 4])
    for i in range(1, n):
        xx = x + int(w * i / n)
        draw_sketch_line(draw, (xx, y), (xx, y + h), color=color, width=3, wobble=1.8 if hand else 0.5, steps=24)

    if random.random() < 0.9:
        yy = y + int(h * random.uniform(0.45, 0.65))
        x1 = x + int(w * random.uniform(0.18, 0.28))
        x2 = x + int(w * random.uniform(0.62, 0.82))
        draw_sketch_line(draw, (x1, yy), (x2, yy), color=color, width=3, wobble=1.8 if hand else 0.5, steps=24)

    add_realistic_dimensions(draw, font, x, y, w, h, dx, dy, hand=hand)


def template_two_level(draw, font, hand=True):
    color = pencil_color()

    x = random.randint(130, 220)
    y = random.randint(280, 370)
    w = random.randint(560, 820)
    h = random.randint(160, 240)
    dx = random.randint(15, 35)
    dy = random.randint(-22, -10)

    draw_box(draw, x, y, w, h, depth_x=dx, depth_y=dy, color=color, width=4, hand=hand)

    x2 = x + random.randint(-10, 90)
    y2 = y + random.randint(-190, -120)
    w2 = int(w * random.uniform(0.55, 0.9))
    h2 = int(h * random.uniform(0.55, 0.85))
    dx2 = random.randint(12, 30)
    dy2 = random.randint(-18, -8)

    draw_box(draw, x2, y2, w2, h2, depth_x=dx2, depth_y=dy2, color=color, width=4, hand=hand)

    draw_sketch_line(draw, (x + w, y), (x2 + w2, y2), color=color, width=3, wobble=1.8 if hand else 0.5, steps=18)
    draw_sketch_line(draw, (x + w, y + h), (x2 + w2, y2 + h2), color=color, width=3, wobble=1.8 if hand else 0.5, steps=18)

    for i in range(random.choice([2, 3])):
        xx = x + int(w * (i + 1) / 3)
        draw_sketch_line(draw, (xx, y), (xx, y + h), color=color, width=3, wobble=1.8 if hand else 0.5, steps=22)

    for i in range(random.choice([1, 2])):
        xx = x2 + int(w2 * (i + 1) / 3)
        draw_sketch_line(draw, (xx, y2), (xx, y2 + h2), color=color, width=3, wobble=1.8 if hand else 0.5, steps=22)

    if random.random() < 0.95:
        yy = y2 + int(h2 * 0.58)
        draw_sketch_line(draw, (x2 + 20, yy), (x2 + w2 - 20, yy), color=color, width=3, wobble=1.8 if hand else 0.5, steps=24)

    draw_dimension(draw, (x, y + h), (x + w, y + h), random.choice([700, 900, 1200]), offset=40, color=color, hand=hand, font=font)
    draw_dimension(draw, (x2, y2), (x2 + w2, y2), random.choice([400, 500, 700]), offset=-38, color=color, hand=hand, font=font)
    draw_dimension(draw, (x + w + 20, y), (x + w + 20, y + h), random.choice([230, 350, 410]), offset=52, color=color, hand=hand, font=font)


def template_cabinet(draw, font, hand=True):
    color = pencil_color()

    x = random.randint(120, 200)
    y = random.randint(180, 260)
    w = random.randint(760, 1020)
    h = random.randint(220, 300)
    dx = random.randint(18, 45)
    dy = random.randint(-28, -10)

    draw_box(draw, x, y, w, h, depth_x=dx, depth_y=dy, color=color, width=4, hand=hand)

    sections = random.choice([3, 4])
    for i in range(1, sections):
        xx = x + int(w * i / sections)
        draw_sketch_line(draw, (xx, y), (xx, y + h), color=color, width=3, wobble=1.8 if hand else 0.5, steps=22)

    if random.random() < 0.9:
        yy1 = y + int(h * 0.42)
        yy2 = y + int(h * 0.70)
        draw_sketch_line(draw, (x + 20, yy1), (x + w - 20, yy1), color=color, width=3, wobble=1.8 if hand else 0.5, steps=24)
        if random.random() < 0.65:
            draw_sketch_line(draw, (x + 20, yy2), (x + w - 30, yy2), color=color, width=3, wobble=1.8 if hand else 0.5, steps=24)

    draw_dimension(draw, (x, y + h), (x + w, y + h), random.choice([700, 900, 1200]), offset=42, color=color, hand=hand, font=font)
    draw_dimension(draw, (x + w + 20, y), (x + w + 20, y + h), random.choice([410, 508, 600]), offset=52, color=color, hand=hand, font=font)
    draw_dimension(draw, (x, y), (x + dx, y + dy), random.choice([170, 250, 300]), offset=-38, color=color, hand=hand, font=font)


def template_table(draw, font, hand=True):
    color = pencil_color()

    x = random.randint(150, 250)
    y = random.randint(260, 390)
    w = random.randint(600, 950)
    h = random.randint(250, 380)

    dx = random.randint(18, 40)
    dy = random.randint(-24, -10)

    # столешница
    top_thickness = random.randint(12, 24)
    draw_box(draw, x, y, w, top_thickness, depth_x=dx, depth_y=dy, color=color, width=4, hand=hand)

    # ножки
    leg_offset = random.randint(25, 70)
    leg_top = y + top_thickness

    draw_sketch_line(draw, (x + leg_offset, leg_top), (x + leg_offset, y + h), color=color, width=4, wobble=1.6 if hand else 0.5, steps=26)
    draw_sketch_line(draw, (x + w - leg_offset, leg_top), (x + w - leg_offset, y + h), color=color, width=4, wobble=1.6 if hand else 0.5, steps=26)

    # иногда задняя перекладина
    if random.random() < 0.55:
        yy = y + int(h * 0.65)
        draw_sketch_line(draw, (x + leg_offset, yy), (x + w - leg_offset, yy), color=color, width=3, wobble=1.6 if hand else 0.5, steps=22)

    # иногда нижняя полка
    if random.random() < 0.4:
        yy = y + int(h * 0.45)
        draw_sketch_line(draw, (x + leg_offset, yy), (x + w - leg_offset, yy), color=color, width=3, wobble=1.6 if hand else 0.5, steps=22)

    # размеры
    draw_dimension(draw, (x, leg_top), (x + w, leg_top), random.choice([800, 1000, 1200]), offset=40, color=color, hand=hand, font=font)
    draw_dimension(draw, (x + w + 20, y), (x + w + 20, y + h), random.choice([700, 750, 800]), offset=50, color=color, hand=hand, font=font)
    draw_dimension(draw, (x, y), (x + dx, y + dy), random.choice([500, 600]), offset=-40, color=color, hand=hand, font=font)


# =========================
# ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЯ
# =========================
def generate_image():
    hand = random.random() < 0.85
    kind = random.choices(
        ["single", "two_level", "cabinet", "table"],
        weights=[0.30, 0.20, 0.15, 0.35],
        k=1
    )[0]

    bg = random.randint(243, 251)
    img = Image.new("RGB", (IMG_W, IMG_H), (bg, bg, bg))
    draw = ImageDraw.Draw(img)
    font = get_font(26)

    if kind == "single":
        template_single_shelf(draw, font, hand=hand)
    elif kind == "two_level":
        template_two_level(draw, font, hand=hand)
    elif kind == "cabinet":
        template_cabinet(draw, font, hand=hand)
    else:
        template_table(draw, font, hand=hand)

    if hand:
        img = add_paper_texture(img)
        if random.random() < 0.75:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.7)))
        if random.random() < 0.65:
            img = perspective_warp(img, max_shift=random.randint(8, 18))
        if random.random() < 0.75:
            img = rotate_image(img, max_angle=4)
        img = pencil_finish(img)
    else:
        if random.random() < 0.2:
            img = perspective_warp(img, max_shift=8)
        if random.random() < 0.2:
            img = rotate_image(img, max_angle=2)

    return img


# =========================
# ЗАПУСК
# =========================
def main():
    random.seed(42)
    np.random.seed(42)

    for i in range(N_IMAGES):
        img = generate_image()
        img.save(OUT_DIR / f"sketch_{i:04d}.png")

    print(f"Готово. Изображения сохранены в: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()





