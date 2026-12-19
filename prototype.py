from playwright.sync_api import sync_playwright
from PIL import Image, ImageOps
import io, time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    page.goto("https://skribbl.io/")
    input("Join a game, then press Enter...")

    canvas = page.locator("canvas").first                   # verify selector
    chat = page.locator("input[placeholder*='guess' i]")    # verify selector
    guessed = set()

    while True:
        png = canvas.screenshot()
        img = Image.open(io.BytesIO(png)).convert("L")
        img = ImageOps.invert(img)            # skribbl: black on white → white on black
        bbox = img.getbbox()                  # crop to the drawing
        if bbox:
            img = img.crop(bbox)
            img = ImageOps.pad(img, (28, 28)) # keep aspect ratio
            for word in predict(img):         # your model → top 3
                if word not in guessed:
                    chat.fill(word)
                    chat.press("Enter")
                    guessed.add(word)
        time.sleep(3)