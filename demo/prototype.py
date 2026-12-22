from playwright.sync_api import sync_playwright
from pathlib import Path
import io, sys, base64
import numpy as np
import torch
from PIL import Image

# make the project root importable, so the script works both as
# "python demo/prototype.py" and "python -m demo.prototype"
DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
sys.path.insert(0, str(ROOT))

from models import NeuralGuesser
from neural_networks import BigCNNDropout
from category_util import get_categories

HTML_PATH = DEMO_DIR / "draw.html"
MODEL_PATH = DEMO_DIR / "model.pt"
SCREENSHOT_PATH = DEMO_DIR / "drawing.png"
SIZE = 28
INK_THRESHOLD = 128     # gray level below which a pixel counts as ink (black)

"""
inputs:
- img: a PIL image, a path to an image, or the raw bytes of a png
- size: width and height of the output

description:
turn a screenshot of the canvas into a size x size float tensor (0 = white, 1 = black),
preprocessed like the training data:
- the QuickDraw "simplified" strokes are cropped to the drawing, aligned to the top-left corner
  and scaled uniformly so the longest side goes from 0 to 255
- image_dataset_creator.drawing_to_image then maps them to 0..size-1 with round()
so we crop to the ink bounding box, scale the longest side to 0..size-1 and set each
ink pixel to 1 at its rounded position (this keeps the lines thin, like the training images)
returns None if the canvas is empty
"""
def image_to_arr(img, size=SIZE):
    if isinstance(img, (bytes, bytearray)):
        img = io.BytesIO(img)
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    gray = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(gray < INK_THRESHOLD)
    if len(xs) == 0:
        return None

    # crop to the drawing and align it to the top-left corner
    xs = xs - xs.min()
    ys = ys - ys.min()

    # uniform scale: the longest side becomes 0..size-1
    longest = max(xs.max(), ys.max(), 1)
    scale = (size - 1) / longest

    arr = torch.zeros(size, size)
    arr[np.round(ys * scale).astype(int), np.round(xs * scale).astype(int)] = 1
    return arr


with sync_playwright() as p:
    categories = get_categories(10)
    # dropout rates do not matter here: load() switches to eval mode, which turns dropout off
    model = NeuralGuesser(BigCNNDropout(len(categories)), categories)
    model.load(MODEL_PATH)      # also restores the class order used in training

    # no_viewport=True lets the page use the whole window instead of playwright's default 1280x720
    browser = p.chromium.launch(headless=False)
    page = browser.new_page(no_viewport=True)

    # playwright ignores --start-maximized for the windows it opens,
    # so we ask chromium (through the DevTools protocol) to maximize this window:
    # it takes the whole screen but keeps the title bar and tabs (not full screen)
    cdp = page.context.new_cdp_session(page)
    window_id = cdp.send("Browser.getWindowForTarget")["windowId"]
    cdp.send("Browser.setWindowBounds", {"windowId": window_id, "bounds": {"windowState": "maximized"}})

    page.goto(HTML_PATH.as_uri())   # file:///C:/... (a plain Windows path is not a valid URL)
    canva = page.locator("canvas")
    canva.wait_for(state="visible", timeout=0)
    # fill the guess and submit the form from javascript instead of text_input.fill() + submit.click():
    # click() sends mouse events (its mouseup stops the stroke being drawn) and fill()/click() move the
    # focus to the form, so the canvas would lose the selection. Here no event reaches the canvas.
    # requestSubmit() fires the "submit" event like the button does, so draw.html handles it as usual.
    SUBMIT_JS = """guess => {
        document.getElementById("text").value = guess;
        document.getElementById("form").requestSubmit();
    }"""

    last_guess = None
    while not page.is_closed():
        # page.screenshot() makes the window flash (playwright resizes the page to capture it),
        # so we read the canvas pixels directly: toDataURL gives "data:image/png;base64,<png>"
        # (only the 800x600 drawing, without the CSS border)
        data_url = canva.evaluate("c => c.toDataURL('image/png')")
        png = base64.b64decode(data_url.split(",", 1)[1])
        SCREENSHOT_PATH.write_bytes(png)    # still saved on disk
        im_arr = image_to_arr(png)

        if im_arr is None:      # empty canvas (start or after Reset)
            last_guess = None
        else:
            guess = model.predict(im_arr.unsqueeze(0))[0]   # predict expects a batch (N, 28, 28)
            if guess != last_guess:     # only submit when the guess changes
                page.evaluate(SUBMIT_JS, guess)
                print("guess:", guess, model.top_guesses(im_arr))
                last_guess = guess

        page.wait_for_timeout(500)     # like time.sleep, but lets playwright keep handling events
