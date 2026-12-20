const chatBody = document.querySelector('#chat-body');
const chatForm = document.querySelector('#chat-form');
const chatInput = document.querySelector('#chat-input');
const listingGrid = document.querySelector('#listing-grid');
const resultsTitle = document.querySelector('#results-title');
const toast = document.querySelector('#toast');
const photos = [
  'https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=700&q=80',
  'https://images.unsplash.com/photo-1600566753086-00f18fb6b3ea?auto=format&fit=crop&w=700&q=80',
  'https://images.unsplash.com/photo-1600585154340-be6161a56a0c?auto=format&fit=crop&w=700&q=80',
  'https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?auto=format&fit=crop&w=700&q=80',
];
let toastTimer;
const conversationHistory = [];

function money(value) {
  return new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(value);
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 2300);
}

function appendMessage(text, who = 'agent') {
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
  message.textContent = text;
  const time = document.createElement('time');
  time.textContent = 'Just now';
  content.append(message, time);
  row.append(content);
  chatBody.append(row);
  chatBody.scrollTop = chatBody.scrollHeight;
}

function renderListings(properties) {
  listingGrid.replaceChildren();
  if (!properties.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.innerHTML = '<span>⌂</span><strong>No matches just yet.</strong><p>Try a different budget or location, or tell us more about what you need.</p>';
    listingGrid.append(empty);
    return;
  }
  properties.forEach((property, index) => {
    const card = document.createElement('article');
    card.className = 'listing-card';
    card.tabIndex = 0;
    card.setAttribute('role', 'button');
    card.setAttribute('aria-label', `View ${property.title} details`);
    const image = document.createElement('div');
    image.className = 'listing-photo';
    image.style.backgroundImage = `url("${photos[index % photos.length]}")`;
    const tag = document.createElement('span');
    tag.className = 'property-tag';
    tag.textContent = property.property_type || 'Home';
    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'save-button';
    save.setAttribute('aria-label', 'Save listing');
    save.textContent = '♡';
    save.addEventListener('click', (event) => {
      event.stopPropagation();
      const saved = save.classList.toggle('saved');
      save.textContent = saved ? '♥' : '♡';
      showToast(saved ? 'Saved to your shortlist' : 'Removed from your shortlist');
    });
    image.append(tag, save);
    const info = document.createElement('div');
    info.className = 'listing-info';
    const title = document.createElement('h4');
    title.className = 'listing-title';
    title.textContent = property.title;
    const location = document.createElement('p');
    location.className = 'listing-loc';
    location.textContent = `⌖  ${property.location}`;
    const meta = document.createElement('div');
    meta.className = 'listing-meta';
    meta.textContent = `${property.bedrooms} beds  ·  ${property.bathrooms} baths  ·  ${property.area_sqft} sqft`;
    const price = document.createElement('div');
    price.className = 'listing-price';
    price.textContent = money(property.price);
    const unit = document.createElement('small');
    unit.textContent = '  ·  listed price';
    price.append(unit);
    info.append(title, location, meta, price);
    card.append(image, info);
    const showDetails = async () => {
      try {
        const response = await fetch(`/properties/${property.id}`);
        if (!response.ok) throw new Error('Could not load listing details.');
        const details = await response.json();
        showToast(`${details.title} · ${details.description || `${details.bedrooms} bedrooms in ${details.location}`}`);
      } catch (error) { showToast(error.message); }
    };
    card.addEventListener('click', showDetails);
    card.addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); showDetails(); } });
    listingGrid.append(card);
  });
}

async function loadListings() {
  try {
    const response = await fetch('/properties');
    if (!response.ok) throw new Error('Listings could not be loaded.');
    const properties = await response.json();
    renderListings(properties.slice(0, 4));
  } catch { showToast('Could not reach the listings service. Is the API running?'); }
}

async function sendMessage(message) {
  appendMessage(message, 'user');
  chatInput.value = '';
  chatInput.disabled = true;
  try {
    const response = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history: conversationHistory.slice(-12) }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Something went wrong. Please try again.');
    appendMessage(result.message);
    conversationHistory.push({ role: 'user', content: message }, { role: 'assistant', content: result.message });
    renderListings(result.properties || []);
    if (result.filters && Object.values(result.filters).some(Boolean)) {
      resultsTitle.textContent = result.properties?.length ? 'Your thoughtful matches' : 'Let’s keep looking';
    }
  } catch (error) {
    appendMessage(error.message || 'I couldn’t reach the search service. Please try again.');
  } finally {
    chatInput.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const message = chatInput.value.trim();
  if (message) sendMessage(message);
});
document.querySelectorAll('[data-prompt]').forEach((button) => button.addEventListener('click', () => sendMessage(button.dataset.prompt)));
document.querySelector('#refresh-listings').addEventListener('click', loadListings);
document.querySelector('.menu-toggle').addEventListener('click', () => document.querySelector('.nav-links').classList.toggle('open'));
loadListings();
