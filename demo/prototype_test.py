from playwright.sync_api import sync_playwright, expect
import io, time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    page.goto("https://skribbl.io/?33C9ElXM")

    name_textarea = page.locator(".input-name")
    name_textarea.wait_for(state="visible",timeout=0)
    name_textarea.fill("AI")
    page.wait_for_selector(".button-play").click()

    #write in chat once he is in
    chat_form = page.locator("#game-chat form")
    chat_form.wait_for(state="visible", timeout=0)  # up to 60 s
    input_chat = chat_form.locator("input")
    input_chat.fill("game")
    input_chat.press("Enter")

    over = page.locator(".overlay-content")
    print(over)
    text_show = over.locator(".text")
    canva = page.locator(".game-canva canvas")
    while True:
        # guesser
        if "choose" not in text_show.inner_html():
            canva.screenshot()
        time.sleep(3)
        
        

    
    #wait for text-show.span to change text
    #if text != "choose a word" -> wait until overlay-content.style.top == -100%

    while True:
        page.wait_for_timeout(1000)  # keeps the browser alive without burning CPU