from PIL import Image


def crop_square(img: Image.Image, box, scale=1.2, size=224):
    """Square crop centred on box=(x,y,w,h), side = max(w,h)*scale; pads with black outside the image."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * scale
    l, t = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    face = img.crop((l, t, l + s, t + s))  # PIL pads out-of-bounds regions with black
    return face.resize((size, size), Image.BICUBIC)
