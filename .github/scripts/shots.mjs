// Opens the built demo page on a desktop and a phone, checks that the browser model loads and
// agrees with the API container, sorts a typed ticket, runs axe, and takes the README pictures.
// Usage: node shots.mjs <page-url> <out-dir>
import AxeBuilder from "@axe-core/playwright";
import { chromium } from "playwright";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch();
const errors = [];
for (const [name, viewport] of [["desktop", { width: 1440, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
  const page = await (await browser.newContext({ viewport })).newPage();
  page.on("pageerror", (e) => errors.push(`${name}: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`${name}: ${m.text()}`));
  await page.goto(url);
  // An answer shows before the model has loaded.
  await page.locator("#goes b").waitFor({ timeout: 5000 });
  await page.waitForFunction(() => document.body.dataset.ready, null, { timeout: 90_000 });
  const state = await page.evaluate(() => ({ ready: document.body.dataset.ready, parity: document.body.dataset.parity, text: document.getElementById("parity").textContent }));
  console.log(name, state);
  if (state.ready !== "1" || state.parity !== "ok") errors.push(`${name}: ${state.text}`);
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${out}/${name}.png` });

  await page.fill("#subject", "Refund please");
  await page.fill("#body", "I cancelled last week but my card was charged again for the yearly plan.");
  await page.waitForTimeout(1500);
  const goes = await page.locator("#goes b").innerText();
  if (goes !== "Billing") errors.push(`${name}: a refund ticket went to ${goes}`);
  if (name === "desktop") {
    await page.screenshot({ path: `${out}/typed.png` });
    await page.getByRole("button", { name: "Hello" }).click();
    await page.waitForTimeout(1200);
    await page.screenshot({ path: `${out}/unsure.png` });
    await page.locator("#new-h").evaluate((e) => scrollTo(0, e.getBoundingClientRect().top + scrollY - 40));
    await page.waitForTimeout(200);
    await page.screenshot({ path: `${out}/exam.png` });
  }
  await page.locator("#cut").fill("0.8");
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) errors.push(`${name}: the page scrolls sideways`);
  const { violations } = await new AxeBuilder({ page }).analyze();
  errors.push(...violations.map((v) => `${name}: ${v.id} on ${v.nodes[0].target}`));
}
await browser.close();
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
