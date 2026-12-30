// Drive the real Studio in a browser at three sizes and capture the wiki.
// PLAYWRIGHT_DIR=<folder with node_modules/playwright> node evaluation/wiki_ui/screenshots.mjs REPO_PATH [URL]
// Needs serve_mock.py and `npm run dev` running. Uses the installed Chrome.
// REAL=1 only views pages already in the server cache (screenshots prefixed real-); nothing is generated.
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(path.join(process.env.PLAYWRIGHT_DIR, 'x.js'))('playwright');
const [repo, url = 'http://127.0.0.1:5173'] = process.argv.slice(2);
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'screenshots');
mkdirSync(out, { recursive: true });

const wanted = process.env.PAGE; // a feature page to capture instead of the first one
const prefix = (process.env.PREFIX ?? (process.env.REAL ? 'real-' : '')) + (wanted ? `${wanted.toLowerCase()}-` : '');
const sizes = { desktop: [1440, 900], tablet: [834, 1112], mobile: [390, 844] };
const browser = await chromium.launch({ channel: 'chrome' });
const report = {};

for (const [name, [width, height]] of Object.entries(sizes)) {
  const page = await browser.newPage({ viewport: { width, height }, hasTouch: name !== 'desktop' });
  const errors = [];
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('pageerror', (error) => errors.push(error.message));
  const panel = page.locator('.wiki-panel');
  const shot = async (label) => {
    await panel.scrollIntoViewIfNeeded();
    await panel.screenshot({ path: path.join(out, `${prefix}${name}-${label}.png`) });
  };
  const overflow = () => page.evaluate(() => {
    const limit = document.documentElement.clientWidth;
    const wide = [...document.querySelectorAll('.wiki-panel, .wiki-panel *')]
      .filter((el) => !el.closest('pre, .react-flow') && el.getBoundingClientRect().right > limit + 1)
      .map((el) => `${el.tagName}.${el.className}`);
    return { page: document.documentElement.scrollWidth - limit, wide: [...new Set(wide)].slice(0, 5) };
  });

  await page.goto(`${url}/#studio-graph`);
  await page.locator('#repository-path').fill(repo);
  await page.locator('#repository-path').press('Enter');
  await page.getByRole('button', { name: 'Build wiki' }).click({ timeout: 60_000 });
  await page.locator('.wiki-columns').waitFor({ timeout: 60_000 });
  const explained = process.env.REAL || await page.locator('.wiki-sources').count();
  if (!explained) {
    await shot('1-structure');
    await page.getByRole('button', { name: 'Explain with AI' }).click();
    await page.locator('.wiki-consent').waitFor({ timeout: 60_000 });
    await shot('2-consent');
    await page.locator('.wiki-consent input[type=checkbox]').check();
    await page.getByRole('button', { name: 'Generate pages' }).click();
    await page.locator('.wiki-sources').first().waitFor({ timeout: 90_000 });
    await page.locator('p[role=status]').waitFor({ state: 'detached', timeout: 90_000 });
  }
  const select = page.getByRole('combobox', { name: 'Wiki page' });
  if (await select.isVisible()) await select.selectOption(wanted ? { label: `Features: ${wanted}` } : { index: 1 });
  else if (wanted) await page.locator('.wiki-tree button.wiki-topic', { hasText: wanted }).first().click();
  else await page.locator('.wiki-tree button.wiki-topic').nth(1).click();
  await page.locator('.wiki-diagram .react-flow__node').first().waitFor();
  await page.waitForTimeout(500);
  await shot('3-page');
  const before = await overflow();
  await page.locator('.wiki-columns article .chat-cite-pill').first().click();
  await page.locator('.wiki-source').waitFor();
  await page.screenshot({ path: path.join(out, `${prefix}${name}-4-source.png`) });
  const source = await page.locator('.wiki-source').boundingBox();
  const close = await page.locator('.wiki-source header button').boundingBox();
  report[name] = {
    overflow: before, overflowWithSource: await overflow(), errors: [...new Set(errors)].slice(0, 5),
    topics: await page.locator('.wiki-tree').isVisible() ? 'tree' : 'select',
    source, closeButtonOnScreen: close && close.y >= 0 && close.y + close.height <= height,
  };
  if (process.env.ASK) { // a follow-up inside the wiki, answered by the mock from a saved reply
    await page.locator('.wiki-source header button').click();
    const ask = page.locator('.wiki-ask');
    await ask.getByRole('textbox', { name: 'Ask a follow-up question' }).fill(process.env.ASK);
    const model = ask.getByRole('textbox', { name: 'Answer model' });
    const provider = ask.getByRole('combobox', { name: 'Answer provider' });
    if (await provider.count()) await provider.selectOption('gemini');
    if (await model.count()) await model.fill('mock-model');
    await ask.getByRole('button', { name: 'Review' }).click();
    await ask.getByRole('checkbox').check({ timeout: 90_000 });
    await ask.getByRole('button', { name: 'Send question' }).click();
    await ask.locator('.wiki-exchange').waitFor({ timeout: 90_000 });
    await ask.screenshot({ path: path.join(out, `${prefix}${name}-5-followup.png`) });
  }
  await page.close();
}
await browser.close();
console.log(JSON.stringify(report, null, 1));
