// Wiki and chat views in both themes, desktop and mobile, from offline fixtures.
// PLAYWRIGHT_DIR=... PREFIX=before- node evaluation/wiki_ui/polish_screenshots.mjs REPO_PATH [URL]
// Needs `serve_mock.py CACHE SAVED_DIR` (mock model, saved replies) and `npm run dev`. No external calls.
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(path.join(process.env.PLAYWRIGHT_DIR, 'x.js'))('playwright');
const [repo, url = 'http://127.0.0.1:5173'] = process.argv.slice(2);
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'screenshots', 'polish');
mkdirSync(out, { recursive: true });
const question = process.env.QUESTION || 'How does a user log in and get a token?';
const browser = await chromium.launch({ channel: 'chrome' });
const report = {};

for (const theme of ['light', 'dark']) {
  for (const [size, [width, height]] of Object.entries({ desktop: [1440, 900], mobile: [390, 844] })) {
    const context = await browser.newContext({ viewport: { width, height }, hasTouch: size === 'mobile' });
    await context.addInitScript((value) => window.localStorage.setItem('importtrail-theme', value), theme);
    const page = await context.newPage();
    const errors = [];
    page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
    page.on('pageerror', (error) => errors.push(error.message));
    const name = (label) => path.join(out, `${process.env.PREFIX || ''}${theme}-${size}-${label}.png`);
    const panel = page.locator('.wiki-panel');
    const open = async (title) => {
      const select = page.getByRole('combobox', { name: 'Wiki page' });
      if (await select.isVisible()) {
        const value = await select.locator('option').filter({ hasText: title }).first().getAttribute('value');
        await select.selectOption(value);
      } else await page.locator('.wiki-tree button.wiki-topic', { hasText: title }).first().click();
      await page.waitForTimeout(900);
    };

    await page.goto(`${url}/#studio-graph`);
    await page.locator('#repository-path').fill(repo);
    await page.locator('#repository-path').press('Enter');
    await page.getByRole('button', { name: 'Build wiki' }).click({ timeout: 90_000 });
    await page.locator('.wiki-columns').waitFor({ timeout: 90_000 });
    if (!(await page.locator('.wiki-summary, .wiki-sources').count())) {
      await page.getByRole('button', { name: 'Explain with AI' }).click();
      const consent = page.locator('.wiki-consent');
      await consent.waitFor({ timeout: 60_000 });
      const agree = consent.locator('input[type=checkbox]');
      if (await agree.count()) {
        await agree.check();
        await page.getByRole('button', { name: 'Generate pages' }).click();
        await page.locator('.wiki-sources').first().waitFor({ timeout: 120_000 });
        await page.locator('p[role=status]').waitFor({ state: 'detached', timeout: 120_000 });
      }
    }
    await open('Overview');
    await panel.screenshot({ path: name('1-overview') });
    await open('Article');
    await panel.screenshot({ path: name('2-article') });
    await page.locator('.wiki-diagram').first().screenshot({ path: name('3-diagram') });
    const full = page.getByRole('button', { name: 'Full screen' });
    if (await full.count()) {
      await full.click();
      await page.waitForTimeout(900);
      await page.screenshot({ path: name('4-fullscreen') });
      await page.keyboard.press('Escape');
    }
    await page.locator('.wiki-columns article .chat-cite-pill').first().click();
    await page.locator('.wiki-source').waitFor();
    await page.waitForTimeout(400);
    await page.screenshot({ path: name('5-source') });
    await page.locator('.wiki-source header button').last().click();

    const ask = page.locator('.wiki-ask');
    await ask.getByRole('textbox', { name: 'Ask a follow-up question' }).fill(question);
    const provider = ask.getByRole('combobox', { name: 'Answer provider' });
    const model = ask.getByRole('textbox', { name: 'Answer model' });
    const defaults = {
      provider: await provider.count() ? await provider.inputValue() : null,
      model: await model.count() ? await model.inputValue() : 'from server list',
    };
    if (await provider.count()) await provider.selectOption('gemini');
    if (await model.count()) await model.fill('mock-model');
    await ask.getByRole('button', { name: 'Review' }).click();
    await ask.locator('.wiki-consent input[type=checkbox]').check({ timeout: 90_000 });
    await ask.getByRole('button', { name: 'Send question' }).click();
    const answer = ask.locator('.wiki-exchange').last();
    await answer.waitFor({ timeout: 90_000 });
    await page.waitForTimeout(500);
    await answer.screenshot({ path: name('6-answer') });
    report[`${theme}-${size}`] = {
      defaults,
      overflow: await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth),
      errors: [...new Set(errors)].slice(0, 4),
    };
    await context.close();
  }
}
console.log(JSON.stringify(report, null, 1));
await browser.close();
