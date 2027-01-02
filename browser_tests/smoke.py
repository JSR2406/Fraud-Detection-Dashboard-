"""Run the actual Streamlit workbench in two fresh browser contexts (synthetic only)."""
import os, subprocess, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
env={**os.environ,"FRAUD_DATA_MODE":"demo","FRAUD_MODEL_PATH":str(root/"nonexistent-review-artifact.joblib"),"FRAUD_API_URL":"","OMP_NUM_THREADS":"2"}
process=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.address","127.0.0.1","--server.port","43133","--server.headless","true","--browser.gatherUsageStats","false"],cwd=root,env=env)
try:
    for _ in range(80):
        try:
            if urllib.request.urlopen("http://127.0.0.1:43133/_stcore/health",timeout=1).status==200:break
        except Exception:time.sleep(.5)
    else: raise RuntimeError("Workbench unavailable")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.getenv("BROWSER_EXECUTABLE") or None,args=["--no-sandbox"])
        for width,height,motion in [(1440,1000,"no-preference"),(390,844,"reduce")]:
            ctx=browser.new_context(viewport={"width":width,"height":height},reduced_motion=motion)
            page=ctx.new_page()
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto("http://127.0.0.1:43133/",wait_until="domcontentloaded")
            page.get_by_text("DEMO / SYNTHETIC DATA IN USE",exact=False).wait_for(timeout=40000)
            page.get_by_text("Dataset snapshot",exact=True).wait_for(timeout=40000)
            page.locator("[data-testid=stPlotlyChart]").last.wait_for(timeout=30000)
            assert not page.locator("[data-testid=stException]").count()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
            page.screenshot(path=f"fraud-{width}.png")
            page.get_by_text("Show dataset sample",exact=True).click()
            page.get_by_text("Fraud-labeled records only",exact=True).click()
            page.get_by_text("Displayed source:",exact=False).wait_for()
            page.get_by_text("02 · Inspect a score →",exact=True).click()
            page.get_by_role("button",name="Run Prediction",exact=False).wait_for(timeout=30000)
            assert not page.locator("[data-testid=stException]").count()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
            page.get_by_role("button",name="Run Prediction",exact=False).click()
            page.get_by_text("No local predictor is available.",exact=False).wait_for(timeout=25000)
            assert not page.locator("[data-testid=stException]").count()
            assert not errors,errors
            page.screenshot(path=f"fraud-predict-{width}.png",full_page=True)
            ctx.close()
            print(f"FraudShield {width}px: source banner, filtered sample, scoring navigation, unavailable-artifact denial.")
        browser.close()
finally:
    process.terminate()
