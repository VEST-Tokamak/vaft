const {test, expect} = require('@playwright/test');
// Discovery gallery (#2486) over the generated projection. A composed site may
// contain an older track that has not shipped it.
test.beforeEach(async ({request}) => {
  const response = await request.get('assets/gallery/plot.json');
  test.skip(response.status() === 404, 'This track has no discovery gallery');
});

const plotGallery = page => page.locator('[data-vaft-gallery="plot"]');
const cards = page => plotGallery(page).locator('[data-vgal-item]');

test('plot gallery renders one batch, searches, and ranks the exact name first', async ({page}) => {
  await page.goto('reference/plot/');
  await expect(cards(page)).toHaveCount(24);
  const search = plotGallery(page).locator('[data-vgal-search]');
  await search.fill('plasma_current_time');
  await expect(cards(page).first()).toHaveAttribute('data-vgal-item', 'plasma_current_time');
  await search.fill('ip');
  await expect(cards(page).filter({hasText: 'plasma_current_time'})).toHaveCount(1);
  await search.fill('zzzz-no-such-plot');
  await expect(plotGallery(page).locator('[data-vgal-empty]')).toBeVisible();
  await plotGallery(page).locator('[data-vgal-empty] [data-vgal-reset]').click();
  await expect(cards(page)).toHaveCount(24);
  expect(new URL(page.url()).search).toBe('');
  await search.fill('q95');
  expect(new URL(page.url()).searchParams.get('q')).toBeNull();
});

test('facets combine AND across and OR within, with counts, and survive a reload', async ({page}) => {
  await page.goto('reference/plot/');
  const gallery = plotGallery(page);
  await expect(cards(page)).toHaveCount(24);
  const data = await (await page.request.get('assets/gallery/plot.json')).json();
  const expected = data.items.filter(i => i.facets.view.includes('time') || i.facets.view.includes('profile'))
    .filter(i => i.facets.subject.includes('equilibrium')).length;
  await gallery.locator('[data-vgal-facet="view"] label', {hasText: /^time/}).click();
  await gallery.locator('[data-vgal-facet="view"] label', {hasText: /^profile/}).click();
  await gallery.locator('[data-vgal-facet="subject"] label', {hasText: /^equilibrium\d/}).click();
  await expect(gallery.locator('[data-vgal-count]')).toHaveText(new RegExp(`^${expected} of `));
  const url = new URL(page.url());
  expect(url.searchParams.get('view').split(',').sort()).toEqual(['profile', 'time']);
  expect(url.searchParams.get('subject')).toBe('equilibrium');
  await page.reload();
  await expect(gallery.locator('[data-vgal-count]')).toHaveText(new RegExp(`^${expected} of `));
  await gallery.locator('[data-vgal-reset]').first().click();
  await expect(gallery.locator('[data-vgal-count]')).toHaveText(`${data.items.length} plots`);
});

test('unknown query values are ignored and a deep link opens the item dialog', async ({page}) => {
  await page.goto('reference/plot/?view=nonsense&subject=plasma_current&item=plasma_current_time&bogus=1');
  const dialog = plotGallery(page).locator('[data-vgal-dialog]');
  await expect(dialog).toBeVisible();
  await expect(dialog.locator('.vgal-qualified')).toHaveText('vaft.omas.plot_plasma_current_time');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  expect(new URL(page.url()).searchParams.get('item')).toBeNull();
  await cards(page).first().locator('button').click();
  await expect(dialog).toBeVisible();
  await dialog.locator('[data-vgal-jump]').click();
  await expect(dialog).toBeHidden();
  await expect(page.locator('section#plasma_current_time[data-catalog="plot"]')).toBeInViewport();
  // the jump keeps the gallery's filters in the address bar
  expect(new URL(page.url()).searchParams.get('subject')).toBe('plasma_current');
});

test('non-rendered plots keep their place and say why', async ({page}) => {
  await page.goto('reference/plot/?preview=no_sample');
  const first = cards(page).first();
  await expect(first.locator('.vgal-placeholder')).toHaveText('No packaged sample can draw it');
  await expect(first.locator('img')).toHaveCount(0);
});

test('diagram gallery filters by representation from declared animations', async ({page}) => {
  await page.goto('reference/diagram/?capability=animated');
  const gallery = page.locator('[data-vaft-gallery="diagram"]');
  const data = await (await page.request.get('assets/gallery/diagram.json')).json();
  const animated = data.items.filter(i => i.facets.capability.includes('animated')).length;
  expect(animated).toBeGreaterThan(0);
  await expect(gallery.locator('[data-vgal-item]')).toHaveCount(Math.min(animated, 24));
});

test('the gallery reflows to one column on a phone without horizontal scroll', async ({page}) => {
  await page.setViewportSize({width: 390, height: 844});
  await page.goto('reference/plot/');
  await expect(cards(page)).toHaveCount(24);
  const columns = await plotGallery(page).locator('[data-vgal-grid]').evaluate(g => getComputedStyle(g).gridTemplateColumns.split(' ').length);
  expect(columns).toBe(1);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
});
