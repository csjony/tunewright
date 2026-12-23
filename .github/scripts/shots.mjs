// Opens the built demo page, checks that the browser model loads and agrees
// with the API container, then takes the README screenshots.
// Usage: node shots.mjs <page-url> <out-dir>
import { chromium } from "playwright";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, colorScheme: "dark", deviceScaleFactor: 2 });
const errors = [];
page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));

await page.goto(url, { waitUntil: "networkidle" });
await page.waitForFunction(() => document.body.dataset.ready, null, { timeout: 90_000 });
const state = await page.evaluate(() => ({ ready: document.body.dataset.ready, parity: document.body.dataset.parity, text: document.getElementById("parity").textContent }));
console.log(state);
if (state.ready !== "1") errors.push(`the model did not load: ${await page.locator("#status").textContent()}`);
if (state.parity !== "ok") errors.push(`browser and API disagree: ${state.text}`);

await page.locator(".examples button", { hasText: "Charged twice" }).click();
await page.waitForTimeout(400);
await page.screenshot({ path: `${out}/try.png` });

// Typing a new ticket updates the answer.
await page.fill("#subject", "Refund please");
await page.fill("#body", "I cancelled last week but my card was charged again for the yearly plan.");
await page.waitForTimeout(700);
const label = await page.locator("#label").textContent();
console.log("typed ticket ->", label);

await page.evaluate(() => { document.activeElement.blur(); document.getElementById("quality").scrollIntoView({ block: "start" }); window.scrollBy(0, -20); });
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/quality.png` });

await page.locator("#cut").fill("0.8");
await page.locator("#threshold").scrollIntoViewIfNeeded();
await page.evaluate(() => document.getElementById("threshold").scrollIntoView({ block: "center" }));
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/threshold.png` });

await page.evaluate(() => { document.getElementById("pipeline").scrollIntoView({ block: "start" }); window.scrollBy(0, -20); });
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/pipeline.png` });

await browser.close();
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
