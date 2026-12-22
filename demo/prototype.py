from playwright.sync_api import sync_playwright, expect
import io, time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    page.goto(r"C:\Users\noela\Desktop\USJ M1 AI\Programation\project\demo\canvas.html")
    canva = page.locator("canvas")
    canva.wait_for(state="visible",timeout=0)
    while True:
        canva.screenshot(path="drawing.png")
        time.sleep(3)
        
        

    
    #wait for text-show.span to change text
    #if text != "choose a word" -> wait until overlay-content.style.top == -100%

    while True:
        page.wait_for_timeout(1000)  # keeps the browser alive without burning CPU