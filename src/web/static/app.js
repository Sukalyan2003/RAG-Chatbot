// Ask your documents: one page, every section in a dialog. No outside libraries.
const $ = (selector, root = document) => root.querySelector(selector);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(child => child !== null && child !== undefined));
  return node;
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body && !(options.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {},
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

// Conversation -------------------------------------------------------------
const conversation = $('#conversation');
const rendered = new Map();

const active = turn => turn.status === 'queued' || turn.status === 'running';
const act = async (turn, action, body = {}) => {
  try { await api(`/api/chat/${turn.id}/${action}`, { method: 'POST', body: JSON.stringify(body) }); }
  catch (error) { toast(error.message); }
  update();
};
const link = (text, href) => el('a', { textContent: text, href, target: '_blank', rel: 'noopener' });
const sourceChip = item => {
  const chip = el('span', { className: 'chip' }, link(`${item.number ? `${item.number}. ` : ''}${item.name}`, item.href));
  if (item.pages.length) {
    chip.append(' · p. ');
    item.pages.forEach((page, i) => chip.append(i ? ', ' : '', link(page, `${item.href}#page=${page}`)));
  }
  return chip;
};

const shownHtml = new Map();
function renderTurn(turn) {
  let node = rendered.get(turn.id);
  if (!node) {
    node = el('article', { className: 'turn' },
      el('div', { className: 'question', textContent: turn.question }),
      el('div', { className: 'answer' }),
      el('div', { className: 'meta' }));
    rendered.set(turn.id, node);
    conversation.append(node);
    $('#empty').hidden = true;
  }
  const answer = $('.answer', node);
  const meta = $('.meta', node);
  if (turn.answer && shownHtml.get(turn.id) !== turn.html) { // page numbers arrive after the last word
    shownHtml.set(turn.id, turn.html);
    answer.innerHTML = turn.html; // rendered and escaped by the server (web/render.py)
  }
  const state = JSON.stringify([turn.status, turn.stage, turn.seconds, turn.sources.length]);
  if (meta.dataset.state === state) return; // leaves links alone while other answers are being written
  meta.dataset.state = state;
  meta.replaceChildren();
  if (turn.status === 'running') {
    meta.append(el('span', { className: 'working', textContent: `${turn.stage} · ${turn.seconds.toFixed(0)}s` }));
    return;
  }
  if (turn.status === 'error') {
    answer.replaceChildren(el('p', { className: 'error', textContent: `No answer: ${turn.error}` }));
  }
  if (turn.sources.length) meta.append(el('span', { textContent: 'Sources' }), ...turn.sources.map(sourceChip));
  meta.append(el('span', { textContent: `${turn.status === 'cancelled' ? 'Stopped · ' : ''}${turn.seconds.toFixed(1)}s` }));
  if (turn.status === 'cancelled' || turn.status === 'error') {
    const again = el('button', { className: 'link', textContent: 'Ask again' });
    again.addEventListener('click', () => send(turn.question));
    meta.append(again);
  }
  if (turn.truncated) meta.append(el('span', { className: 'error', textContent: 'Stopped at the length limit. Raise "Longest answer" in Settings, or ask for the rest.' }));
}

// Queue: waiting questions stay above the text box until it is their turn.
let running = null;
function renderQueue(turns) {
  running = turns.find(turn => turn.status === 'running') || null;
  const waiting = turns.filter(turn => turn.status === 'queued');
  const busy = turns.some(active);
  $('#stop').hidden = !busy;
  $('#send').textContent = busy ? 'Add to queue' : 'Ask';
  $('#send').classList.toggle('primary', !busy);
  $('#hint').hidden = !busy;
  $('#queue').hidden = !waiting.length;
  const key = waiting.map(turn => turn.id).join();
  if ($('#queue').dataset.key === key) return;
  $('#queue').dataset.key = key;
  $('#queue-count').textContent = `Up next (${waiting.length})`;
  $('#queue-list').replaceChildren(...waiting.map((turn, i) => {
    const button = (label, title, work, disabled = false) => {
      const node = el('button', { type: 'button', textContent: label, title, ariaLabel: `${title}: ${turn.question}`, disabled });
      node.addEventListener('click', work);
      return node;
    };
    return el('li', {}, el('span', { textContent: turn.question }),
      button('↑', 'Move up', () => act(turn, 'move', { up: true }), i === 0),
      button('Edit', 'Edit', async () => { await act(turn, 'cancel'); question.value = turn.question; question.focus(); }),
      button('Remove', 'Remove', () => act(turn, 'cancel')));
  }));
}
async function update() {
  const { turns } = await api('/api/chat');
  turns.filter(turn => turn.status !== 'queued').forEach(renderTurn);
  renderQueue(turns);
  return turns;
}

let following = null;
async function follow() {
  if (following) return;
  following = true;
  try {
    for (;;) {
      if (!(await update()).some(active)) break;
      if (atBottom) window.scrollTo({ top: document.body.scrollHeight });
      await new Promise(resolve => setTimeout(resolve, 300));
    }
  } catch (error) {
    toast(`Lost contact with the server: ${error.message}`);
  } finally {
    following = false;
    if (atBottom) window.scrollTo({ top: document.body.scrollHeight });
  }
}
let atBottom = true;
window.addEventListener('scroll', () => {
  atBottom = window.innerHeight + window.scrollY >= document.body.scrollHeight - 80;
});

const question = $('#question');
question.addEventListener('input', () => { question.style.height = 'auto'; question.style.height = `${question.scrollHeight}px`; });
question.addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  // While an answer is being written, plain Enter does nothing: queueing is a deliberate step.
  if ($('#stop').hidden || event.ctrlKey || event.metaKey) $('#composer').requestSubmit();
});
$('#composer').addEventListener('submit', async event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text) return;
  question.value = ''; question.style.height = 'auto';
  if (!await send(text)) question.value = text;
});
async function send(text) {
  try {
    await api('/api/chat', { method: 'POST', body: JSON.stringify({ message: text }) });
    await update();
    atBottom = true;
    window.scrollTo({ top: document.body.scrollHeight });
    follow();
    return true;
  } catch (error) { toast(error.message); return false; }
}
$('#stop').addEventListener('click', () => { if (running) act(running, 'cancel'); });
$('#new-chat').addEventListener('click', async () => {
  await api('/api/chat/clear', { method: 'POST' });
  rendered.forEach(node => node.remove()); rendered.clear();
  $('#empty').hidden = false;
  update();
});

function toast(message) {
  const note = el('div', { className: 'turn' }, el('p', { className: 'error', textContent: message }));
  conversation.append(note);
  setTimeout(() => note.remove(), 8000);
}

// Status line --------------------------------------------------------------
async function refreshStatus() {
  try {
    const info = await api('/api/overview');
    const passages = info.stats?.chunks_loaded;
    $('#status').textContent = info.error ? `Not ready: ${info.error}`
      : !info.ready ? 'Loading the document index…'
      : `${info.role} · ${info.chat_model} · ${passages ?? 0} passages`;
    if (!info.ready && !info.error) setTimeout(refreshStatus, 2000);
  } catch { $('#status').textContent = 'Server unavailable'; }
}

// Dialogs ------------------------------------------------------------------
const loaders = { documents: loadDocuments, quotes: loadQuotes, overview: loadOverview, settings: loadSettings };
document.addEventListener('click', event => {
  const opener = event.target.closest('[data-open]');
  if (opener) {
    const dialog = document.getElementById(opener.dataset.open);
    dialog.showModal();
    loaders[dialog.id]?.();
  }
  if (event.target.closest('.close')) event.target.closest('dialog').close();
});
document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close(); // click on the backdrop
}));

// Documents
async function loadDocuments() {
  const list = $('#doclist');
  list.replaceChildren(el('li', { className: 'muted', textContent: 'Loading…' }));
  try {
    const { documents, passages } = await api('/api/documents');
    $('#doc-count').textContent = `${documents.length} files · ${passages} passages`;
    list.replaceChildren(...(documents.length ? documents.map(doc => {
      const remove = el('button', { textContent: 'Remove' });
      remove.addEventListener('click', async () => {
        if (!confirm(`Remove ${doc.document} from the index? The file itself is not deleted.`)) return;
        remove.disabled = true;
        try { await api(`/api/documents?source=${encodeURIComponent(doc.source)}`, { method: 'DELETE' }); loadDocuments(); refreshStatus(); }
        catch (error) { remove.disabled = false; alert(error.message); }
      });
      return el('li', {}, el('span', {}, link(doc.document, doc.href)), el('span', { className: 'muted', textContent: `${doc.chunks} passages` }), remove);
    }) : [el('li', { className: 'muted', textContent: 'Nothing indexed yet. Add files above.' })]));
  } catch (error) { list.replaceChildren(el('li', { className: 'error', textContent: error.message })); }
}
async function runJob(job) {
  const box = $('#job'); box.hidden = false;
  for (;;) {
    const state = await api(`/api/jobs/${job.id}`);
    const share = state.total ? Math.round(100 * (state.current || 0) / state.total) : (state.status === 'done' ? 100 : 8);
    $('#job-bar').style.width = `${share}%`;
    $('#job-text').textContent = state.status === 'queued' ? 'Waiting for the current answer to finish…'
      : state.status === 'running' ? `${state.stage}${state.total ? ` · ${state.current} of ${state.total}` : ''}`
      : state.message;
    $('#job-text').className = state.status === 'error' ? 'error' : '';
    if (state.status === 'done' || state.status === 'error') break;
    await new Promise(resolve => setTimeout(resolve, 700));
  }
  loadDocuments(); refreshStatus();
}
async function upload(files) {
  if (!files.length) return;
  const form = new FormData();
  [...files].forEach(file => form.append('files', file));
  try { await runJob(await api('/api/documents', { method: 'POST', body: form })); }
  catch (error) { $('#job').hidden = false; $('#job-text').textContent = error.message; $('#job-text').className = 'error'; }
}
$('#files').addEventListener('change', event => { upload(event.target.files); event.target.value = ''; });
const drop = $('#drop');
['dragenter', 'dragover'].forEach(name => drop.addEventListener(name, event => { event.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(name => drop.addEventListener(name, () => drop.classList.remove('over')));
drop.addEventListener('drop', event => { event.preventDefault(); upload(event.dataTransfer.files); });
$('#url-form').addEventListener('submit', async event => {
  event.preventDefault();
  try { await runJob(await api('/api/documents/url', { method: 'POST', body: JSON.stringify({ url: $('#url').value }) })); $('#url').value = ''; }
  catch (error) { $('#job').hidden = false; $('#job-text').textContent = error.message; $('#job-text').className = 'error'; }
});

// Quotes
function showSnapshot(state) {
  $('#quote-folder').value = state.source; $('#quote-index').value = state.index;
  $('#quote-snapshot').textContent = state.snapshot
    ? `Indexed ${state.snapshot.files} files at ${state.snapshot.synced_at}. Changes appear after Refresh.`
    : 'No index yet for this folder. Select Refresh index.';
}
async function loadQuotes() { try { showSnapshot(await api('/api/quotes')); } catch (error) { $('#quote-snapshot').textContent = error.message; } }
$('#quote-form').addEventListener('submit', async event => {
  event.preventDefault();
  const results = $('#quote-results');
  try {
    const state = await api(`/api/quotes?q=${encodeURIComponent($('#quote-q').value)}`);
    showSnapshot(state);
    results.replaceChildren(...(state.matches.length ? state.matches.map((hit, i) => el('div', { className: 'quote' },
      el('strong', { textContent: `[${i + 1}] ${hit.source}` }),
      el('div', { className: 'muted', textContent: `Lines ${hit.start_line}–${hit.end_line}${hit.heading ? ` · ${hit.heading}` : ''}` }),
      el('pre', { textContent: hit.content }),
      el('details', {}, el('summary', { textContent: 'Citation details' }),
        el('pre', { textContent: `SHA-256: ${hit.version_sha256}\nCharacters: [${hit.start_char}, ${hit.end_char})\nChunk: ${hit.chunk_id}` })),
    )) : [el('p', { className: 'muted', textContent: 'No keyword matches. That does not prove the answer is absent.' })]));
  } catch (error) { results.replaceChildren(el('p', { className: 'error', textContent: error.message })); }
});
$('#quote-refresh').addEventListener('submit', async event => {
  event.preventDefault();
  $('#quote-snapshot').textContent = 'Refreshing…';
  try { showSnapshot(await api('/api/quotes/refresh', { method: 'POST', body: JSON.stringify({ source: $('#quote-folder').value, index: $('#quote-index').value }) })); }
  catch (error) { $('#quote-snapshot').textContent = error.message; }
});

// Overview
async function loadOverview() {
  const body = $('#overview-body');
  body.replaceChildren(el('p', { className: 'muted', textContent: 'Loading…' }));
  try {
    const info = await api('/api/overview');
    const stats = info.stats || {};
    const done = info.answers.filter(a => a.status === 'done');
    const average = done.length ? (done.reduce((sum, a) => sum + a.seconds, 0) / done.length).toFixed(1) + 's' : '—';
    const card = (label, value) => el('div', { className: 'card' }, el('b', { textContent: value }), el('span', { className: 'muted', textContent: label }));
    const loaded = info.ollama.loaded.map(m => `${m.name} (${m.size_vram && m.size && m.size_vram >= m.size ? 'GPU' : 'part CPU'})`).join(', ');
    body.replaceChildren(
      el('div', { className: 'cards' },
        card('documents', stats.documents_loaded ?? '—'), card('passages', stats.chunks_loaded ?? '—'),
        card('answers this session', done.length), card('average answer time', average)),
      el('p', {}, el('strong', { textContent: 'Engine: ' }), info.error ? el('span', { className: 'error', textContent: info.error }) : (info.ready ? 'ready' : 'loading')),
      el('p', {}, el('strong', { textContent: 'Ollama: ' }), info.ollama.reachable ? `running${loaded ? ` · loaded: ${loaded}` : ' · no model loaded right now'}` : el('span', { className: 'error', textContent: 'not reachable' })),
      el('p', {}, el('strong', { textContent: 'Models: ' }), `answers ${info.chat_model}, search ${info.embedding_model}`),
      el('p', { className: 'muted', textContent: `Role ${info.role} · configuration ${info.config_path}` }),
    );
  } catch (error) { body.replaceChildren(el('p', { className: 'error', textContent: error.message })); }
}

// Settings
async function loadSettings() {
  const form = $('#settings-form');
  const s = await api('/api/settings');
  const field = (label, name, value, attrs = {}) => el('label', {}, label, el('input', { name, value: value ?? '', ...attrs }));
  const select = (label, name, options, value) => el('label', {}, label,
    el('select', { name }, ...options.map(option => el('option', { value: option, textContent: option, selected: option === value }))));
  form.replaceChildren(
    select('Role', 'role', s.roles, s.role),
    field('Answer model (Ollama tag)', 'llm.model', s.llm.model),
    field('Creativity (temperature 0–2)', 'llm.temperature', s.llm.temperature, { type: 'number', step: '0.1', min: 0, max: 2 }),
    field('Longest answer (tokens)', 'llm.max_tokens', s.llm.max_tokens, { type: 'number', min: 64, max: 8192 }),
    field('Passages per answer', 'retrieval.max_results', s.retrieval.max_results, { type: 'number', min: 1, max: 20 }),
    field('Minimum match score (0–1)', 'retrieval.similarity_threshold', s.retrieval.similarity_threshold, { type: 'number', step: '0.05', min: 0, max: 1 }),
    select('Search for questions runs on', 'embedding.device', ['cpu', 'gpu'], s.embedding.device),
    select('Indexing new files runs on', 'embedding.ingest_device', ['gpu', 'cpu'], s.embedding.ingest_device || 'gpu'),
    el('label', { className: 'check full' }, el('input', { type: 'checkbox', name: 'system.enable_source_attribution', checked: !!s.system.enable_source_attribution }), 'Name the source files under each answer'),
    el('p', { className: 'muted full', textContent: 'Search on the CPU keeps the answer model loaded on the 4 GB GPU; indexing on the GPU is about 4–5× faster.' }),
    el('div', { className: 'full' }, el('button', { className: 'primary', textContent: 'Save settings' }), ' ', el('span', { id: 'settings-note', className: 'muted' })),
  );
}
$('#settings-form').addEventListener('submit', async event => {
  event.preventDefault();
  const body = { llm: {}, retrieval: {}, embedding: {}, system: {} };
  for (const input of event.target.querySelectorAll('[name]')) {
    const value = input.type === 'checkbox' ? input.checked : input.value;
    if (input.name === 'role') body.role = value;
    else { const [section, key] = input.name.split('.'); body[section][key] = value; }
  }
  try { await api('/api/settings', { method: 'POST', body: JSON.stringify(body) }); $('#settings-note').textContent = 'Saved. The engine reloads on the next question.'; refreshStatus(); }
  catch (error) { $('#settings-note').textContent = error.message; }
});

refreshStatus();
follow();
