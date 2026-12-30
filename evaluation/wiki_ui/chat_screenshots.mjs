// Ask one saved question in the real Studio chat and capture the answer.
// PLAYWRIGHT_DIR=... PREFIX=before- node evaluation/wiki_ui/chat_screenshots.mjs REPO_PATH [URL]
// Needs `serve_mock.py CACHE SAVED_DIR` and `npm run dev` running.
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(path.join(process.env.PLAYWRIGHT_DIR, 'x.js'))('playwright');
const [repo, url = 'http://127.0.0.1:5173'] = process.argv.slice(2);
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'screenshots');
mkdirSync(out, { recursive: true });
const question = process.env.QUESTION || 'How does a user log in and get a token?';
const browser = await chromium.launch({ channel: 'chrome' });

for (const [name, [width, height]] of Object.entries({ desktop: [1440, 900], mobile: [390, 844] })) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.goto(`${url}/#studio-graph`);
  await page.locator('#repository-path').fill(repo);
  await page.locator('#repository-path').press('Enter');
  const chat = page.locator('.chat-panel');
  await chat.waitFor({ timeout: 60_000 });
  await chat.scrollIntoViewIfNeeded();
  await page.getByRole('tab', { name: 'AI chat' }).click();
  const index = chat.getByRole('button', { name: 'Index repository' }).first();
  if (await index.isVisible().catch(() => false)) await index.click();
  const provider = chat.getByRole('combobox', { name: /provider/i });
  if (!(await provider.isVisible().catch(() => false))) await chat.getByRole('button', { name: /settings|change/i }).first().click();
  await provider.selectOption('gemini');
  const model = chat.getByRole('textbox', { name: /model/i });
  if (await model.isVisible().catch(() => false)) await model.fill('mock-model');
  await chat.getByRole('textbox', { name: 'Codebase question' }).fill(question);
  await chat.getByRole('button', { name: /Preview evidence/ }).click();
  const send = chat.getByRole('button', { name: 'Send question to AI' });
  await send.waitFor({ timeout: 90_000 });
  // The consent box nearest the send button belongs to this preview.
  const consent = chat.getByRole('checkbox', { name: /send|shar|consent|agree|excerpt/i }).last();
  await consent.check();
  await send.click();
  const answer = chat.locator('.chat-bubble-assistant').last();
  await answer.waitFor({ timeout: 90_000 });
  await page.waitForTimeout(500);
  await answer.screenshot({ path: path.join(out, `${process.env.PREFIX || ''}chat-${name}.png`) });
  await page.close();
}
await browser.close();
