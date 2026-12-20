/**
 * Buyer interface for the Estate AI assistant.
 *
 * Talks to the v1 API with a publishable key scoped to chat:write and
 * properties:read. That key is safe in client code the way a payment
 * provider's publishable key is — it identifies the brokerage, grants nothing
 * but chat and read access, and is rate limited per tenant. It is read from
 * localStorage rather than baked into this file so the repository carries no
 * credential.
 */

const API = {
  properties: '/v1/properties',
  chat: '/v1/chat',
};

const KEY_STORAGE = 'estate_api_key';
const SESSION_STORAGE = 'estate_session_ref';

const chatBody = document.querySelector('#chat-body');
const chatForm = document.querySelector('#chat-form');
const chatInput = document.querySelector('#chat-input');
const listingGrid = document.querySelector('#listing-grid');
const resultsTitle = document.querySelector('#results-title');
const toast = document.querySelector('#toast');

let toastTimer;
let conversationId = null;
let sending = false;

/** A stable per-browser id, so a visitor keeps one conversation thread. */
function sessionRef() {
  let ref = localStorage.getItem(SESSION_STORAGE);
  if (!ref) {
    ref = (crypto.randomUUID?.() ?? `s-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    localStorage.setItem(SESSION_STORAGE, ref);
  }
  return ref;
}

function apiKey() {
  return (localStorage.getItem(KEY_STORAGE) || '').trim();
}

function headers() {
  const value = { 'Content-Type': 'application/json' };
  const key = apiKey();
  if (key) value['X-API-Key'] = key;
  return value;
}

function money(value) {
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  }).format(value);
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3200);
}

/**
 * Read the error shape the API returns, rather than guessing from the status.
 */
async function describeError(response) {
  try {
    const body = await response.json();
    return body?.error?.message || `Request failed (${response.status}).`;
  } catch {
    return `Request failed (${response.status}).`;
  }
}

function appendMessage(text, who = 'agent', options = {}) {
  const row = document.createElement('div');
  row.className = `chat-message ${who === 'user' ? 'user-message' : 'agent-message'}`;

  if (who !== 'user') {
    const avatar = document.createElement('span');
    avatar.className = 'message-avatar';
    avatar.textContent = 'h';
    row.append(avatar);
  }

  const content = document.createElement('div');
  const message = document.createElement('p');
  // textContent, never innerHTML: this string came from a language model.
  message.textContent = text;
  content.append(message);

  if (options.citations?.length) {
    const cites = document.createElement('div');
    cites.className = 'message-citations';
    const label = document.createElement('span');
    label.textContent = 'From our catalogue: ';
    cites.append(label);
    options.citations.forEach((citation, index) => {
      const chip = document.createElement('code');
      chip.textContent = citation.ref;
      chip.title = citation.label || citation.ref;
      cites.append(chip);
      if (index < options.citations.length - 1) cites.append(document.createTextNode(' '));
    });
    content.append(cites);
  }

  if (options.ungrounded) {
    // The server already replaced or rewrote the answer; this explains why the
    // reply is cautious rather than leaving it looking evasive.
    const note = document.createElement('p');
    note.className = 'message-note';
    note.textContent = 'Held back: this could not be confirmed against our listings.';
    content.append(note);
  }

  const time = document.createElement('time');
  time.textContent = new Date().toLocaleTimeString('en-IN', {
    hour: '2-digit',
    minute: '2-digit',
  });
  content.append(time);

  row.append(content);
  chatBody.append(row);
  chatBody.scrollTop = chatBody.scrollHeight;
  return row;
}

function showTyping() {
  const row = appendMessage('Looking…', 'agent');
  row.classList.add('is-typing');
  return row;
}

function renderListings(properties) {
  listingGrid.replaceChildren();

  if (!properties.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    const icon = document.createElement('span');
    icon.textContent = '⌂';
    const heading = document.createElement('strong');
    heading.textContent = 'No matches just yet.';
    const copy = document.createElement('p');
    copy.textContent = 'Try a different budget or area, or tell us more about what you need.';
    empty.append(icon, heading, copy);
    listingGrid.append(empty);
    return;
  }

  properties.forEach((property) => {
    const card = document.createElement('article');
    card.className = 'listing-card';
    card.tabIndex = 0;
    card.setAttribute('role', 'button');
    card.setAttribute('aria-label', `View ${property.title}`);

    const image = document.createElement('div');
    image.className = 'listing-photo';
    const photo = property.media?.find((m) => m.kind === 'photo')?.url;
    if (photo) {
      // Set as a style property rather than interpolated into a template, so a
      // crafted URL cannot break out of the declaration.
      image.style.backgroundImage = `url("${encodeURI(photo)}")`;
    } else {
      image.classList.add('listing-photo-placeholder');
    }

    const tag = document.createElement('span');
    tag.className = 'property-tag';
    tag.textContent = (property.property_type || 'home').replace(/_/g, ' ');

    const ref = document.createElement('span');
    ref.className = 'listing-ref';
    ref.textContent = property.reference_code;

    image.append(tag, ref);

    const info = document.createElement('div');
    info.className = 'listing-info';

    const title = document.createElement('h4');
    title.className = 'listing-title';
    title.textContent = property.title;

    const location = document.createElement('p');
    location.className = 'listing-loc';
    location.textContent = [property.locality, property.city].filter(Boolean).join(', ');

    const meta = document.createElement('div');
    meta.className = 'listing-meta';
    const bits = [];
    if (property.bedrooms) bits.push(`${property.bedrooms} bed`);
    if (property.bathrooms) bits.push(`${property.bathrooms} bath`);
    if (property.area_sqft) bits.push(`${Math.round(property.area_sqft)} sqft`);
    meta.textContent = bits.join('  ·  ');

    const price = document.createElement('div');
    price.className = 'listing-price';
    price.textContent = property.price_display || money(property.price);
    const unit = document.createElement('small');
    unit.textContent = property.listing_type === 'rent' ? '  per month' : '  listed price';
    price.append(unit);

    info.append(title, location, meta, price);
    card.append(image, info);

    const openDetails = () => {
      const lines = [
        property.title,
        [property.locality, property.city].filter(Boolean).join(', '),
        property.price_display,
        property.furnishing?.replace(/_/g, ' '),
        property.amenities?.length ? property.amenities.slice(0, 4).join(', ') : null,
      ].filter(Boolean);
      showToast(lines.join(' · '));
    };
    card.addEventListener('click', openDetails);
    card.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        openDetails();
      }
    });

    listingGrid.append(card);
  });
}

async function loadListings() {
  if (!apiKey()) return;
  try {
    const response = await fetch(`${API.properties}?limit=4`, { headers: headers() });
    if (!response.ok) throw new Error(await describeError(response));
    const body = await response.json();
    renderListings(body.items || []);
    resultsTitle.textContent = body.total
      ? `${body.total} place${body.total === 1 ? '' : 's'} on our books`
      : 'Places with potential';
  } catch (error) {
    showToast(error.message);
  }
}

async function sendMessage(message) {
  if (sending) return;

  if (!apiKey()) {
    appendMessage(
      'This demo needs a publishable API key. Run the seed script and paste the ' +
        'key it prints into the field above.',
    );
    return;
  }

  sending = true;
  appendMessage(message, 'user');
  chatInput.value = '';
  chatInput.disabled = true;
  const typing = showTyping();

  try {
    const response = await fetch(API.chat, {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        session_ref: sessionRef(),
        channel: 'web',
      }),
    });

    typing.remove();

    if (!response.ok) {
      const detail = await describeError(response);
      appendMessage(
        response.status === 503
          ? 'Our assistant is briefly unavailable. Please try again in a moment.'
          : detail,
      );
      return;
    }

    const result = await response.json();
    conversationId = result.conversation_id || conversationId;

    appendMessage(result.message, 'agent', {
      citations: result.citations || [],
      ungrounded: result.grounded === false,
    });

    if (result.properties?.length) {
      renderListings(result.properties);
      resultsTitle.textContent = 'Matches for you';
    } else if (result.tools_used?.includes('search_listings')) {
      renderListings([]);
      resultsTitle.textContent = 'Let’s keep looking';
    }
  } catch {
    typing.remove();
    appendMessage('I couldn’t reach the search service. Please check your connection.');
  } finally {
    sending = false;
    chatInput.disabled = false;
    chatInput.focus();
  }
}

/** A small control for pasting the demo key; a real embed supplies its own. */
function mountKeyControl() {
  const holder = document.querySelector('#api-key-control');
  if (!holder) return;

  const input = holder.querySelector('input');
  const status = holder.querySelector('.key-status');
  input.value = apiKey();

  const update = () => {
    const value = input.value.trim();
    if (value) {
      localStorage.setItem(KEY_STORAGE, value);
      status.textContent = 'Key saved for this browser.';
      holder.classList.remove('key-missing');
      loadListings();
    } else {
      localStorage.removeItem(KEY_STORAGE);
      status.textContent = 'No key set.';
      holder.classList.add('key-missing');
    }
  };

  input.addEventListener('change', update);
  holder.querySelector('button').addEventListener('click', update);
  if (!apiKey()) {
    holder.classList.add('key-missing');
    status.textContent = 'Paste the key printed by scripts/seed.py.';
  } else {
    status.textContent = 'Key saved for this browser.';
  }
}

chatForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const message = chatInput.value.trim();
  if (message) sendMessage(message);
});

document.querySelectorAll('[data-prompt]').forEach((button) =>
  button.addEventListener('click', () => sendMessage(button.dataset.prompt)),
);

document.querySelector('#refresh-listings')?.addEventListener('click', loadListings);
document.querySelector('.menu-toggle')?.addEventListener('click', () =>
  document.querySelector('.nav-links').classList.toggle('open'),
);

mountKeyControl();
loadListings();
