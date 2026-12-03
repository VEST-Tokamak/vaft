// Discovery gallery over the generated projection (#2486).
// Loads assets/gallery/<kind>.json only on a page that has [data-vaft-gallery];
// draws cards in batches ("Show more", no infinite scroll: the full entries
// follow the gallery) with lazy previews; filters by text (AND over tokens)
// and facets (AND across facets, OR within one); keeps state in the query string
// (?search=..., not ?q=, which the theme's site-wide search owns).
(function () {
  'use strict';
  if (window.VAFTGalleryLoaded) return;
  window.VAFTGalleryLoaded = true;
  var BATCH = 24;
  var active = [];

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      if (key === 'text') node.textContent = attrs[key];
      else if (key === 'class') node.className = attrs[key];
      else if (attrs[key] !== null && attrs[key] !== undefined) node.setAttribute(key, attrs[key]);
    });
    (children || []).forEach(function (child) { if (child) node.appendChild(child); });
    return node;
  }

  function norm(text) { return String(text || '').toLowerCase(); }
  function tokens(query) {
    return norm(query).split(/[\s,]+/).filter(Boolean);
  }

  // One search text per item: everything a reader may type, lower-cased, with
  // underscore-free variants so "q95" finds "q_95" and "plasma current" finds
  // "plasma_current".
  function haystack(item) {
    var parts = [item.id, item.title, item.qualified_name, item.summary].concat(item.keywords || [], item.badges || []);
    Object.keys(item.facets || {}).forEach(function (key) { parts = parts.concat(item.facets[key]); });
    var text = norm(parts.join(' '));
    return text + ' ' + text.replace(/_/g, '') + ' ' + text.replace(/_/g, ' ');
  }

  // Exact id, then id prefix, then a match in the id, then anywhere; ties keep
  // catalog order, so results are deterministic.
  function rank(item, words) {
    if (!words.length) return 3;
    var id = norm(item.id), joined = words.join('_');
    if (id === joined) return 0;
    if (id.indexOf(joined) === 0) return 1;
    if (words.every(function (w) { return id.indexOf(w) !== -1; })) return 2;
    return 3;
  }

  function readState(gallery) {
    var params = new URLSearchParams(window.location.search);
    var state = { q: params.get('search') || '', facets: {}, item: params.get('item') || '', layout: params.get('layout') === 'list' ? 'list' : 'grid' };
    gallery.facets.forEach(function (facet) {
      var known = facet.values.map(function (v) { return v.value; });
      var raw = params.get(facet.key);
      // unknown values are dropped silently: an old or hand-edited link still opens
      var chosen = raw ? raw.split(',').filter(function (v) { return known.indexOf(v) !== -1; }) : [];
      if (chosen.length) state.facets[facet.key] = chosen;
    });
    return state;
  }

  function writeState(context, push) {
    var params = new URLSearchParams(window.location.search);
    ['search', 'item', 'layout'].forEach(function (key) { params.delete(key); });
    context.gallery.facets.forEach(function (facet) { params.delete(facet.key); });
    var state = context.state;
    if (state.q) params.set('search', state.q);
    context.gallery.facets.forEach(function (facet) {
      if ((state.facets[facet.key] || []).length) params.set(facet.key, state.facets[facet.key].join(','));
    });
    if (state.layout !== 'grid') params.set('layout', state.layout);
    if (state.item) params.set('item', state.item);
    var query = params.toString();
    var url = window.location.pathname + (query ? '?' + query : '') + window.location.hash;
    window.history[push ? 'pushState' : 'replaceState'](window.history.state, '', url);
  }

  function matches(item, state, words, skip) {
    for (var i = 0; i < words.length; i++) if (item._text.indexOf(words[i]) === -1) return false;
    var keys = Object.keys(state.facets);
    for (var k = 0; k < keys.length; k++) {
      var key = keys[k];
      if (key === skip) continue;
      var chosen = state.facets[key], values = item.facets[key] || [];
      if (!chosen.some(function (v) { return values.indexOf(v) !== -1; })) return false;
    }
    return true;
  }

  function preview(context, item, large) {
    var p = item.preview || {};
    if (p.status === 'rendered' && p.src) {
      return el('img', { src: context.baseurl + '/' + p.src, alt: p.alt || item.title, loading: 'lazy', decoding: 'async', class: 'vgal-img' + (large ? ' vgal-img-large' : '') });
    }
    return el('span', { class: 'vgal-placeholder', text: p.reason || 'No preview' });
  }

  function card(context, item) {
    var open = el('button', { type: 'button', class: 'vgal-card-open', 'data-vgal-open': item.id, 'aria-label': 'Details of ' + item.title });
    open.appendChild(el('span', { class: 'vgal-frame' }, [preview(context, item, false)]));
    var meta = el('span', { class: 'vgal-meta' });
    meta.appendChild(el('code', { class: 'vgal-title', text: item.title }));
    var badges = el('span', { class: 'vgal-badges' });
    (item.badges || []).forEach(function (b) { badges.appendChild(el('span', { class: 'vgal-badge', text: b })); });
    if (item.status && item.status !== 'canonical') badges.appendChild(el('span', { class: 'vgal-badge vgal-badge-warn', text: item.status }));
    if (item.preview && item.preview.stale) badges.appendChild(el('span', { class: 'vgal-badge vgal-badge-warn', title: item.preview.stale, text: 'stale preview' }));
    if (item.preview && item.preview.caption) badges.appendChild(el('span', { class: 'vgal-badge vgal-badge-quiet', text: item.preview.caption }));
    meta.appendChild(badges);
    meta.appendChild(el('span', { class: 'vgal-summary', text: item.summary }));
    open.appendChild(meta);
    return el('li', { class: 'vgal-card', 'data-vgal-item': item.id }, [open]);
  }

  function renderFacets(context, results) {
    var root = context.root.querySelector('[data-vgal-facets]');
    root.textContent = '';
    var secondary = el('details', { class: 'vgal-more-facets' }, [el('summary', { text: 'More filters' })]);
    var anySecondary = false;
    context.gallery.facets.forEach(function (facet) {
      // disjunctive counts: how many results this value would give with every
      // other active filter kept, so a reader sees what choosing it adds
      var counts = {};
      context.items.forEach(function (item) {
        if (!matches(item, context.state, context.words, facet.key)) return;
        (item.facets[facet.key] || []).forEach(function (v) { counts[v] = (counts[v] || 0) + 1; });
      });
      var chosen = context.state.facets[facet.key] || [];
      var group = el('fieldset', { class: 'vgal-facet', 'data-vgal-facet': facet.key }, [el('legend', { text: facet.label })]);
      var list = el('div', { class: 'vgal-facet-values' });
      facet.values.forEach(function (value) {
        var checked = chosen.indexOf(value.value) !== -1;
        var count = counts[value.value] || 0;
        if (!count && !checked) return;
        var input = el('input', { type: 'checkbox', value: value.value, 'data-vgal-value': facet.key });
        input.checked = checked;
        list.appendChild(el('label', { class: 'vgal-chip' + (checked ? ' is-on' : '') }, [input, el('span', { text: value.label }), el('span', { class: 'vgal-chip-count', text: String(count) })]));
      });
      group.appendChild(list);
      if (facet.tier === 'secondary') { secondary.appendChild(group); anySecondary = true; }
      else root.appendChild(group);
    });
    if (anySecondary) {
      secondary.open = context.gallery.facets.some(function (f) { return f.tier === 'secondary' && (context.state.facets[f.key] || []).length; }) || context.secondaryOpen;
      secondary.addEventListener('toggle', function () { context.secondaryOpen = secondary.open; });
      root.appendChild(secondary);
    }
  }

  function render(context) {
    var state = context.state;
    context.words = tokens(state.q);
    var results = context.items.filter(function (item) { return matches(item, state, context.words, null); });
    results.sort(function (a, b) { return (rank(a, context.words) - rank(b, context.words)) || (a._order - b._order); });
    context.results = results;
    context.shown = 0;
    var grid = context.root.querySelector('[data-vgal-grid]');
    grid.textContent = '';
    grid.dataset.layout = state.layout;
    context.root.querySelectorAll('[data-vgal-layout]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.vgalLayout === state.layout)); });
    renderFacets(context, results);
    var filtered = state.q || Object.keys(state.facets).length;
    context.root.querySelector('[data-vgal-count]').textContent = (filtered ? results.length + ' of ' : '') + context.items.length + ' ' + context.noun;
    context.root.querySelectorAll('[data-vgal-reset]').forEach(function (b) { if (b.closest('[data-vgal-empty]') === null) b.hidden = !filtered; });
    context.root.querySelector('[data-vgal-empty]').hidden = results.length !== 0;
    more(context);
  }

  function more(context) {
    var grid = context.root.querySelector('[data-vgal-grid]');
    var next = context.results.slice(context.shown, context.shown + BATCH);
    next.forEach(function (item) { grid.appendChild(card(context, item)); });
    context.shown += next.length;
    var button = context.root.querySelector('[data-vgal-more]');
    var left = context.results.length - context.shown;
    button.hidden = left <= 0;
    button.textContent = 'Show ' + Math.min(left, BATCH) + ' more (' + left + ' left)';
  }

  function detail(context, id, push) {
    var item = context.byId[id];
    var dialog = context.root.querySelector('[data-vgal-dialog]');
    if (!item) {
      // an unknown ?item= (renamed plot, old link) is dropped, not kept in the URL
      if (context.state.item) { context.state.item = ''; writeState(context, false); }
      return;
    }
    context.state.item = id;
    var target = context.root.querySelector('[data-vgal-detail]');
    target.textContent = '';
    var permalink = window.location.origin + window.location.pathname + '#' + id;
    var facts = el('dl', { class: 'vgal-facts' });
    context.gallery.facets.forEach(function (facet) {
      var values = item.facets[facet.key] || [];
      if (!values.length) return;
      var labels = values.map(function (v) { var found = facet.values.filter(function (x) { return x.value === v; })[0]; return found ? found.label : v; });
      facts.appendChild(el('dt', { text: facet.label }));
      facts.appendChild(el('dd', { text: labels.join(', ') }));
    });
    var p = item.preview || {};
    var reason = p.status !== 'rendered' ? el('p', { class: 'vgal-note', text: p.reason }) : null;
    var stale = p.stale ? el('p', { class: 'vgal-note', text: 'Stale preview: ' + p.stale }) : null;
    var jump = el('a', { href: '#' + id, class: 'vgal-jump', 'data-vgal-jump': id, text: 'Full entry: signature, guidance, source' });
    var full = p.status === 'rendered' && p.src ? el('a', { href: context.baseurl + '/' + p.src, class: 'vgal-full', target: '_blank', rel: 'noopener', text: 'Open full resolution' }) : null;
    target.appendChild(el('h3', { id: 'vgal-dialog-title-' + context.kind, class: 'vgal-dialog-title no_toc' }, [el('code', { text: item.title })]));
    target.appendChild(el('p', { class: 'vgal-qualified' }, [el('code', { text: item.qualified_name })]));
    target.appendChild(el('div', { class: 'vgal-dialog-preview' }, [preview(context, item, true)]));
    [reason, stale, el('p', { text: item.summary }), facts].forEach(function (n) { if (n) target.appendChild(n); });
    target.appendChild(el('p', { class: 'vgal-links' }, [jump, full, el('a', { href: permalink, class: 'vgal-permalink', 'data-vgal-permalink': '', text: 'Copy permalink' })]));
    writeState(context, push);
    context.opener = document.activeElement;
    if (!dialog.open) { if (dialog.showModal) dialog.showModal(); else dialog.setAttribute('open', ''); }
    if (window.MathJax && window.MathJax.typesetPromise) window.MathJax.typesetPromise([target]).catch(function () {});
  }

  function closeDetail(context, fromHistory, keepFocus) {
    var dialog = context.root.querySelector('[data-vgal-dialog]');
    if (dialog.open) dialog.close();
    if (context.state.item) {
      context.state.item = '';
      if (!fromHistory) writeState(context, false);
    }
    if (keepFocus) return;
    var back = context.opener || context.root.querySelector('[data-vgal-search]');
    if (back && document.contains(back)) back.focus({ preventScroll: true });
  }

  function mount(root) {
    var controller = new AbortController();
    var signal = controller.signal;
    var context = { root: root, kind: root.dataset.vaftGallery, baseurl: root.dataset.baseurl || '', noun: root.dataset.noun || 'entries', secondaryOpen: false };
    active.push(controller);
    var status = root.querySelector('[data-vgal-status]');
    fetch(root.dataset.src, { signal: signal, credentials: 'same-origin' })
      .then(function (response) { if (!response.ok) throw new Error('HTTP ' + response.status); return response.json(); })
      .then(function (gallery) {
        if (!gallery || !Array.isArray(gallery.items)) throw new Error('the gallery data is empty');
        context.gallery = gallery;
        context.items = gallery.items.map(function (item, index) { item._order = index; item._text = haystack(item); return item; });
        context.byId = {};
        context.items.forEach(function (item) { context.byId[item.id] = item; });
        context.state = readState(gallery);
        var search = root.querySelector('[data-vgal-search]');
        search.value = context.state.q;
        search.disabled = false;
        status.hidden = true;
        render(context);
        if (context.state.item) detail(context, context.state.item, false);

        var timer;
        search.addEventListener('input', function () {
          clearTimeout(timer);
          timer = setTimeout(function () { context.state.q = search.value.trim(); writeState(context, false); render(context); }, 120);
        }, { signal: signal });
        root.addEventListener('change', function (event) {
          var input = event.target.closest('[data-vgal-value]');
          if (!input) return;
          var key = input.dataset.vgalValue, chosen = (context.state.facets[key] || []).filter(function (v) { return v !== input.value; });
          if (input.checked) chosen.push(input.value);
          if (chosen.length) context.state.facets[key] = chosen; else delete context.state.facets[key];
          writeState(context, false);
          render(context);
          var again = root.querySelector('[data-vgal-value="' + key + '"][value="' + CSS.escape(input.value) + '"]');
          if (again) again.focus();
        }, { signal: signal });
        root.addEventListener('click', function (event) {
          var open = event.target.closest('[data-vgal-open]');
          if (open) { detail(context, open.dataset.vgalOpen, true); return; }
          if (event.target.closest('[data-vgal-more]')) { more(context); return; }
          if (event.target.closest('[data-vgal-reset]')) {
            context.state.q = ''; context.state.facets = {}; search.value = '';
            writeState(context, false); render(context); search.focus(); return;
          }
          var layout = event.target.closest('[data-vgal-layout]');
          if (layout) { context.state.layout = layout.dataset.vgalLayout; writeState(context, false); render(context); return; }
          var permalink = event.target.closest('[data-vgal-permalink]');
          if (permalink) {
            // the theme navigates every in-article link itself and drops the
            // query string; copy instead of navigating inside the dialog
            event.preventDefault();
            event.stopPropagation();
            if (navigator.clipboard) navigator.clipboard.writeText(permalink.href).then(function () { permalink.textContent = 'Permalink copied'; }, function () {});
            return;
          }
          var jump = event.target.closest('[data-vgal-jump]');
          if (jump) {
            event.stopPropagation();
            // leave the dialog without pulling focus back to the card, then let
            // the theme's hash handling scroll the full entry into view
            event.preventDefault();
            closeDetail(context, false, true);
            var id = jump.dataset.vgalJump;
            if (window.location.hash === '#' + id) window.dispatchEvent(new HashChangeEvent('hashchange'));
            else window.location.hash = id;
            var section = document.getElementById(id);
            var heading = section && section.querySelector('a[href="#' + id + '"]');
            if (heading) heading.focus({ preventScroll: true });
          }
        }, { signal: signal });
        var dialog = root.querySelector('[data-vgal-dialog]');
        dialog.addEventListener('close', function () { if (context.state.item) closeDetail(context, false); }, { signal: signal });
        dialog.addEventListener('click', function (event) { if (event.target === dialog) closeDetail(context, false); }, { signal: signal });
        window.addEventListener('popstate', function () {
          var next = readState(gallery);
          // history moves between in-page anchors leave the gallery alone
          if (JSON.stringify(next) === JSON.stringify(context.state)) return;
          var reopen = next.item;
          context.state = next;
          search.value = next.q;
          render(context);
          if (reopen) detail(context, reopen, false); else closeDetail(context, true);
        }, { signal: signal });
      })
      .catch(function (error) {
        if (error.name === 'AbortError') return;
        status.hidden = false;
        status.textContent = 'The gallery could not be loaded (' + error.message + '). Every entry is listed in full below.';
      });
  }

  function cleanup() {
    active.forEach(function (c) { c.abort(); });
    active = [];
  }

  function init() {
    cleanup();
    document.querySelectorAll('[data-vaft-gallery]').forEach(mount);
  }

  window.VAFTGallery = { init: init, cleanup: cleanup };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
  window.addEventListener('pagehide', cleanup);
  // a page restored from the back/forward cache keeps its DOM but not the
  // listeners cleanup() aborted
  window.addEventListener('pageshow', function (event) { if (event.persisted) init(); });
  if (typeof require === 'function') require(['gitbook'], function (gitbook) { gitbook.events.on('page.change', init); });
})();
