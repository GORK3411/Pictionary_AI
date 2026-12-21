from playwright.sync_api import sync_playwright
from PIL import Image, ImageOps
import io, time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    page.goto("https://www.google.com/")
    