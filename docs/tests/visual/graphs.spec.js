const { test, expect } = require('@playwright/test');

// The generated interactive graphs. These drive the real snapshot the
// build generated, so they name modules that exist in every VAFT tree rather
// than counts that change with each commit.

const count = (page) => page.locator('[data-vg-count]');

async function openExplorer(page, hash = '') {
  await page.goto(`reference/dependency-graph/${hash}`);
  await expect(count(page)).toContainText(/\d+ nodes/);
}

async function search(page, query) {
  const box = page.locator('[data-vg-search]');
  await box.fill(query);
  await box.press('Enter');
}

test('the dependency explorer initializes on the package view', async ({ page }) => {
  await openExplorer(page);
  await expect(page.locator('[data-vg-status]')).toBeHidden();
  await expect(page.locator('input[name="vg-level"][value="packages"]')).toBeChecked();
  await expect(page.locator('.vg-details')).toContainText('Select a node');
  const shown = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().length);
  expect(shown).toBeGreaterThan(5);
});

test('search finds a module and opens its details', async ({ page }) => {
  await openExplorer(page);
  await search(page, 'vaft.formula.geometry');
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula.geometry');
  await expect(page).toHaveURL(/focus=vaft\.formula\.geometry/);
  await expect(page.locator('input[name="vg-level"][value="modules"]')).toBeChecked();
  await expect(page.locator('.vg-details')).toContainText('Dependencies (imports)');
  await expect(page.locator('.vg-details')).toContainText('Dependents (imported by)');
});

test('the neighbourhood direction restricts the view', async ({ page }) => {
  await openExplorer(page, '#level=modules&focus=vaft.formula');
  const both = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().length);
  await page.locator('input[name="vg-direction"][value="out"]').check();
  await expect(page).toHaveURL(/direction=out/);
  const out = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().length);
  expect(out).toBeLessThan(both);
  const sources = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.edges()
    .map((edge) => edge.source().id()));
  expect(new Set(sources)).not.toContain('vaft.process');
});

test('a public object links to its API page and its pinned source', async ({ page }) => {
  await openExplorer(page);
  const id = await page.evaluate(() => {
    const data = document.querySelector('.vg-root').vaftGraph.data;
    return data.api.find((entry) => entry.api_url && entry.source.line > 0).id;
  });
  await search(page, id);
  const row = page.locator(`.vg-details [data-api="${id}"]`);
  await expect(row).toHaveClass(/vg-highlight/);
  await expect(row.locator('a', { hasText: 'API documentation' })).toHaveAttribute('href', /\/reference\/api\/[^/]+\/#/);
  await expect(row.locator('a', { hasText: 'Source' }))
    .toHaveAttribute('href', /github\.com\/VEST-Tokamak\/vaft\/blob\/[0-9a-f]{40}\/vaft\/.+#L\d+-L\d+/);
});

test('clicking an API object keeps its module selected and highlights the object', async ({ page }) => {
  await openExplorer(page, '#level=modules&focus=vaft.formula.geometry&api=show');
  const id = await page.evaluate(() => {
    const leaf = document.querySelector('.vg-root').vaftGraph.cy.nodes('.vg-api')[0];
    leaf.emit('tap');
    return leaf.id();
  });
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula.geometry');
  await expect(page.locator(`.vg-details [data-api="${id}"]`)).toHaveClass(/vg-highlight/);
  const leaves = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes('.vg-api').length);
  expect(leaves).toBeGreaterThan(0);
});

test('a module focus survives a round trip through the package level', async ({ page }) => {
  await openExplorer(page, '#level=modules&focus=vaft.formula.geometry');
  await page.locator('input[name="vg-level"][value="packages"]').check();
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula');
  await page.locator('input[name="vg-level"][value="modules"]').check();
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula.geometry');
});

test('an ordinary in-page anchor does not reset the explorer', async ({ page }) => {
  await openExplorer(page, '#level=modules&focus=vaft.formula.geometry');
  await page.evaluate(() => { window.location.hash = 'some-heading'; });
  await page.waitForTimeout(300);
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula.geometry');
});

test('a real click selects the node under the pointer after the page has scrolled', async ({ page }) => {
  await openExplorer(page);
  // GitBook scrolls an inner element, not the window; Cytoscape must not use a stale canvas offset.
  await page.evaluate(() => document.querySelector('.vg-canvas').scrollIntoView({ block: 'center' }));
  await page.waitForTimeout(300);
  const before = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.pan());
  const point = await page.evaluate(() => {
    const viewer = document.querySelector('.vg-root').vaftGraph;
    const box = viewer.cy.container().getBoundingClientRect();
    const position = viewer.cy.getElementById('vaft.formula').renderedPosition();
    return { x: box.left + position.x, y: box.top + position.y };
  });
  await page.mouse.move(point.x, point.y);
  await page.mouse.down();
  await page.mouse.up();
  await expect(page.locator('.vg-title')).toHaveText('vaft.formula');
  // and moving the pointer afterwards no longer drags the view along
  const panAfterClick = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.pan());
  await page.mouse.move(point.x + 200, point.y + 120, { steps: 8 });
  await page.waitForTimeout(200);
  const panAfterMove = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.pan());
  expect(panAfterMove).toEqual(panAfterClick);
  expect(before).toBeTruthy();
});

test('without JavaScript the page still explains itself', async ({ browser }) => {
  const context = await browser.newContext({ javaScriptEnabled: false });
  const page = await context.newPage();
  await page.goto(`${test.info().project.use.baseURL}reference/dependency-graph/`);
  await expect(page.locator('[data-vg-status]')).toContainText('needs JavaScript');
  await expect(page.locator('.page-inner')).toContainText('an arrow from');
  await context.close();
});

// The pipeline lineage explorer.

async function openPipelines(page, hash = '') {
  await page.goto(`reference/pipeline-graph/${hash}`);
  await expect(count(page)).toContainText(/\d+ nodes/);
}

const shownIds = (page) => page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().map((n) => n.id()));

test('the pipeline explorer loads the rule graph of both pipelines', async ({ page }) => {
  await openPipelines(page);
  await expect(page.locator('input[name="vg-view"][value="rules"]')).toBeChecked();
  const ids = await shownIds(page);
  expect(ids).toContain('routine:generate_efit_ods');
  expect(ids).toContain('corrective:generate_core_profiles_ods');
});

test('pipeline switching restricts the graph', async ({ page }) => {
  await openPipelines(page);
  await page.locator('input[name="vg-pipelines"][value="routine"]').uncheck();
  const ids = await shownIds(page);
  expect(ids.some((id) => id.startsWith('routine:'))).toBe(false);
  expect(ids).toContain('corrective:generate_thomson_ods');
});

test('view switching shows jobs, artifacts and publication', async ({ page }) => {
  await openPipelines(page);
  for (const [view, kind] of [['dag', 'job'], ['artifacts', 'artifact'], ['publication', 'stage']]) {
    await page.locator(`input[name="vg-view"][value="${view}"]`).check();
    const kinds = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().map((n) => n.data('kind')));
    expect(kinds).toContain(kind);
  }
});

test('selecting a rule shows its artifacts and a pipeline-1 reference as a non-execution edge', async ({ page }) => {
  await openPipelines(page, '#focus=corrective:generate_core_profiles_ods');
  const details = page.locator('.vg-details');
  await expect(details).toContainText('Scientific references (consulted, not scheduled)');
  await expect(details).toContainText('generate_efit_ods');
  await expect(details).toContainText('Outputs');
  const kinds = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.edges()
    .filter((e) => e.source().id() === 'routine:generate_efit_ods').map((e) => e.data('kind')));
  expect(kinds.length).toBeGreaterThan(0);
  expect(new Set(kinds)).toEqual(new Set(['scientific_reference']));
  await expect(details.locator('a', { hasText: 'Snakefile' })).toHaveAttribute('href', /blob\/[0-9a-f]{40}\/workflow\/.+Snakefile#L\d+/);
});

test('selecting a stage shows what it owns and where it is published, offline', async ({ page }) => {
  const remote = [];
  page.on('request', (request) => { if (!request.url().startsWith('http://127.0.0.1') && !request.url().startsWith('http://localhost')) remote.push(request.url()); });
  await openPipelines(page, '#view=publication&focus=stage:eddy');
  const details = page.locator('.vg-details');
  await expect(details).toContainText('Owns (publishes only these IDS)');
  await expect(details).toContainText('pf_passive');
  await expect(details).toContainText('replicate_eddy_to_hsds');
  expect(remote.filter((url) => /hsds|:5101/.test(url))).toEqual([]);
});

// The scientific ontology explorer.

async function openOntology(page, hash = '') {
  await page.goto(`reference/ontology/${hash}`);
  await expect(count(page)).toContainText(/\d+ nodes/);
}

test('ontology search preserves discovery routes and distinguishes the explicit NUBEAM code ID', async ({ page }) => {
  await openOntology(page);
  const nodeId = page.locator('.vg-details .vg-meta code').first();
  for (const [query, expectedId] of [
    ['delta_prime', 'concept:ntms'],
    ['bootstrap_current', 'concept:neoclassical'],
    ['connection_length', 'concept:field_line_topology'],
    ['linear_spectrum', 'concept:gyrokinetics'],
    ['nubeam', 'machine:nbi'],
    ['code:nubeam', 'code:nubeam'],
    ['null_field', 'concept:vacuum'],
  ]) {
    await search(page, query);
    await expect(nodeId).toBeVisible();
    await expect(nodeId).toHaveText(expectedId);
    await expect(page.locator('[data-vg-search-result]')).toBeEmpty();
  }
});

test('the ontology explorer opens on the compact concepts view', async ({ page }) => {
  await openOntology(page);
  await expect(page.locator('input[name="vg-view"][value="concepts"]')).toBeChecked();
  const kinds = await page.evaluate(() => document.querySelector('.vg-root').vaftGraph.cy.nodes().map((n) => n.data('kind')));
  expect(kinds).toContain('concept');
  expect(kinds).not.toContain('dd_path');
});

test('an alias resolves to its canonical concept, and a family member stays itself', async ({ page }) => {
  await openOntology(page);
  await search(page, 'I_p');
  await expect(page.locator('.vg-title')).toHaveText('plasma_current');
  await expect(page.locator('.vg-details')).toContainText('Aliases');
  await search(page, 'beta_n');
  await expect(page.locator('.vg-title')).toHaveText('beta_n');
  await expect(page.locator('.vg-details')).toContainText('member of');
  // case is part of a name: "IP" is not the registered alias "ip"
  await search(page, 'IP');
  await expect(page.locator('.vg-title')).not.toHaveText('plasma_current');
});

test('the representations view shows where a concept lives in the Data Dictionary', async ({ page }) => {
  await openOntology(page, '#view=representations&focus=concept:plasma_current');
  await expect(page.locator('.vg-details')).toContainText('magnetics/ip(:)/data');
  const ids = await shownIds(page);
  expect(ids).toContain('dd:magnetics/ip(:)/data');
});

test('the assessment view links a concept to the check that assesses it', async ({ page }) => {
  await openOntology(page, '#view=assessment&focus=concept:plasma_current');
  await expect(page.locator('.vg-details')).toContainText('diagnostic_fit.ip');
});

test('assessment details show the transformation axis and Fourier convention', async ({ page }) => {
  await openOntology(page, '#view=assessment&focus=validation:verification.harmonic_phase_convention');
  const details = page.locator('.vg-details');
  await expect(details).toContainText('axis: transformation');

  await openOntology(page, '#view=assessment&focus=convention:fourier_helical_harmonic');
  await expect(details.locator('li')).toContainText([
    'kernel sign: 1', 'coefficient scale: 2', 'toroidal angle: imas_phi',
    'phase origin: phi = 0', 'poloidal angle: pest',
  ]);
});

test('a physical model lists the ordering quantities it assumes, and each names its kernel', async ({ page }) => {
  await openOntology(page);
  await search(page, 'ideal_single_fluid_mhd');
  await expect(page.locator('input[name="vg-view"][value="assessment"]')).toBeChecked();
  await expect(page.locator('.vg-title')).toHaveText('ideal_single_fluid_mhd');
  await expect(page.locator('.vg-details')).toContainText('assumes');
  await expect(page.locator('.vg-details [data-focus="ordering_quantity:lundquist_number"]')).toHaveCount(1);
  await search(page, 'lundquist_number');
  await expect(page.locator('.vg-details')).toContainText('assumed by');
  await expect(page.locator('.vg-details')).toContainText('provided by');
});

test('adapter details show both the inherited TGLF contract and its uncovered closure', async ({ page }) => {
  await openOntology(page, '#view=assessment&focus=code:gacode');
  const details = page.locator('.vg-details');
  await expect(details).toContainText('tglf: gyrokinetic_delta_f (inherited)');
  await expect(details).toContainText('tglf: a reduced model adds its own closure or fit');
  await expect(details.locator('[data-focus="model:gyrokinetic_delta_f"]')).toHaveCount(1);
});

test('contract uses and physical assumptions have separate traversal labels and filters', async ({ page }) => {
  await openOntology(page, '#view=assessment&focus=code:gpec&relations=uses_contract,assumes');
  const details = page.locator('.vg-details');
  const uses = page.getByRole('checkbox', { name: 'uses contract in listed modes', exact: true });
  const assumes = page.getByRole('checkbox', { name: 'assumes', exact: true });
  await expect(uses).toBeChecked();
  await expect(assumes).toBeChecked();
  await expect(details.locator('h4', { hasText: 'uses contract in listed modes' })).toHaveCount(1);
  const ideal = details.locator('[data-focus="model:ideal_single_fluid_mhd"]');
  await expect(ideal.locator('..')).toContainText('dcon_ideal (governing)');
  await expect(ideal.locator('..')).toContainText('rdcon_rmatch (outer_solution)');
  const layer = details.locator('[data-focus="model:resistive_mhd"]');
  await expect(layer.locator('..')).toContainText('rdcon_rmatch (layer_solution)');
  await expect(layer.locator('..')).not.toContainText('dcon_ideal');
  await ideal.click();
  await expect(details).toContainText('contract used by adapter modes of');
  await expect(details.locator('[data-focus="code:gpec"]').locator('..')).toContainText('rdcon_rmatch (outer_solution)');
  await expect(details.locator('h4', { hasText: /^assumes / })).toHaveCount(1);
  const ordering = 'ordering_quantity:lundquist_number';
  await assumes.uncheck();
  expect(await shownIds(page)).toContain('code:gpec');
  expect(await shownIds(page)).not.toContain(ordering);
  await expect(details.locator(`[data-focus="${ordering}"]`)).toHaveCount(0);
  await assumes.check();
  await uses.uncheck();
  expect(await shownIds(page)).not.toContain('code:gpec');
  expect(await shownIds(page)).toContain(ordering);
  await expect(details.locator('[data-focus="code:gpec"]')).toHaveCount(0);
  await details.locator(`[data-focus="${ordering}"]`).click();
  await expect(details).toContainText('assumed by');
});

test('in-site navigation between the explorers leaks no handlers or dividers', async ({ page }) => {
  await page.goto('workflows/start-here/');
  for (const label of ['Dependency explorer', 'Pipeline lineage explorer', 'Dependency explorer']) {
    if (await page.evaluate(() => innerWidth <= 1240 && !document.querySelector('.book').classList.contains('with-summary'))) {
      await page.locator('.book-header .fa-align-justify').locator('..').click();
    }
    await page.locator('.book-summary a', { hasText: label }).first().click();
    await expect(page.locator('.vg-root[data-vg-mounted]')).toHaveCount(1);
    await expect(count(page)).toContainText(/\d+ nodes/);
  }
  const state = await page.evaluate(() => ({
    mouseup: ((jQuery._data(document.body, 'events') || {}).mouseup || []).length,
    dividers: document.querySelectorAll('.divider-content-summary').length,
  }));
  expect(state.mouseup).toBeLessThanOrEqual(1);
  expect(state.dividers).toBeLessThanOrEqual(1);
  if (await page.evaluate(() => innerWidth > 1240)) {
    expect(state).toEqual({ mouseup: 1, dividers: 1 });
  }
});
