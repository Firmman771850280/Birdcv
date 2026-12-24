"""Draw prediction examples with pixel-space matching and labeled panels."""

import numpy as np
from PIL import Image, ImageDraw

from .metrics import match_frame


def outlined(image, boxes, colors):
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    for box, color in zip(boxes, colors, strict=True):
        draw.rectangle(tuple(np.rint(box).astype(int)), outline=color, width=2)
    return result


# Matching is used only for diagnostic colors; annotations never enter detector prediction.
def comparison(image, truth, predictions):
    from PIL import ImageFont

    width, height = image.shape[1], image.shape[0]
    panels = [("Official annotation", truth, None)] + [
        (name, boxes, scores) for name, boxes, scores in predictions
    ]
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    header, gap, footer = 64, 12, 32
    canvas = Image.new(
        "RGB", (width * cols + gap, rows * (height + header + gap) + footer), "white"
    )
    draw = ImageDraw.Draw(canvas)
    for index, (name, boxes, scores) in enumerate(panels):
        x = index % cols * (width + gap)
        y = index // cols * (height + header + gap)
        if scores is None:
            colors = ["#36b5ff"] * len(boxes)
            details = f"{len(boxes)} labelled birds"
        else:
            matches = match_frame(boxes, scores, truth)
            tp = int((matches >= 0).sum())
            colors = ["#17b86b" if hit >= 0 else "#f29432" for hit in matches]
            details = f"TP {tp} / FP {len(boxes)-tp} / FN {len(truth)-tp}"
        draw.text((x + 6, y + 3), name, font=ImageFont.load_default(size=22), fill="#163346")
        draw.text((x + 6, y + 31), details, font=ImageFont.load_default(size=19), fill="#526977")
        canvas.paste(outlined(image, boxes, colors), (x, y + header))
    draw.text(
        (8, canvas.height - footer + 5),
        "Blue: labels   Green: matched   Orange: unmatched under official labels",
        font=ImageFont.load_default(size=18),
        fill="#163346",
    )
    return canvas
