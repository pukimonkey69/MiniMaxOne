// Enlarged reference pictures: hover a card, or a <Picture N> tag in a prompt.
let box, timer;
function hide() { clearTimeout(timer); timer = null; box?.remove(); box = null; }

// `clear` is the area the picture must not cover; it goes to the right, else wherever it fits.
function show({ src, name }, clear) {
  hide();
  box = document.createElement('div');
  box.className = 'm3one-ref-preview';
  box.setAttribute('role', 'tooltip');
  const place = () => {
    if (!box) return;
    const { width, height } = box.getBoundingClientRect(), gap = 10, fit = (value, size, room) => Math.max(4, Math.min(value, room - size - 4));
    const x = fit(clear.left, width, innerWidth), y = fit(clear.top, height, innerHeight), below = clear.bottom + gap;
    const right = [clear.right + gap, y], above = [x, clear.top - height - gap], beside = [right, [clear.left - width - gap, y]];
    const [left, top] = [...(clear.beside ? beside : []), above, [x, below], ...beside]
      .find(([l, t]) => l >= 0 && t >= 0 && l + width <= innerWidth && t + height <= innerHeight) ?? [x, y];
    box.style.left = `${left}px`; box.style.top = `${top}px`;
  };
  if (src) { const image = document.createElement('img'); image.alt = ''; image.onload = place; image.src = src; box.append(image); }
  box.append(name);
  document.body.append(box);
  place();
}

export function installReferenceHover(root) {
  root.addEventListener('pointerover', event => {
    const card = event.target.closest?.('.m3td-asset'), image = card?.querySelector('img');
    if (!image || event.buttons || event.target.closest('button')) return hide();
    if (card.contains(event.relatedTarget) && box) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (!card.isConnected) return;
      const bin = card.closest('.m3td-bin,.m3td-segment-bin').getBoundingClientRect(), column = card.closest('.m3one-left')?.getBoundingClientRect() ?? bin;
      show({ src: image.src, name: `${card.querySelector('.m3td-asset-tag').textContent} ${card.querySelector('.m3td-asset-name').textContent}` },
        { beside: true, left: bin.left, right: column.right, top: bin.top, bottom: bin.bottom });
    }, 200);
  });
  root.addEventListener('pointerleave', hide);
  for (const type of ['pointerdown', 'dragstart', 'wheel']) root.addEventListener(type, hide, { capture: true, passive: true });
  return hide;
}

// A textarea cannot colour words, so a copy of the text behind it carries the highlights.
// `picture(number)` returns { src, name, missing }. The owner repaints after every data change.
export function attachPromptRefs(input, picture) {
  const wrap = document.createElement('div'), ink = document.createElement('div');
  wrap.className = 'm3td-prompt-wrap'; ink.className = 'm3td-prompt-ink'; ink.setAttribute('aria-hidden', 'true');
  input.before(wrap); wrap.append(ink, input);
  const layout = () => {
    const css = getComputedStyle(input);
    for (const key of ['font', 'letterSpacing', 'padding', 'tabSize', 'lineHeight']) ink.style[key] = css[key];
    ink.style.width = `${parseFloat(css.width) - (input.offsetWidth - input.clientWidth - 2)}px`; // exact: rounding moves line breaks
    ink.style.height = `${input.offsetHeight}px`;
    ink.scrollTop = input.scrollTop;
  };
  const paint = () => {
    ink.replaceChildren(...input.value.split(/(<Picture\s+\d+>)/i).map((text, index) => {
      if (index % 2 === 0) return text;
      const mark = document.createElement('mark'), number = Number(text.match(/\d+/)[0]);
      mark.textContent = text; mark.dataset.picture = number;
      mark.classList.toggle('missing', !!picture(number).missing);
      return mark;
    }), '\n');
    layout();
  };
  let over = null;
  const leave = () => { over = null; hide(); };
  input.addEventListener('input', leave);
  input.addEventListener('scroll', () => { leave(); ink.scrollTop = input.scrollTop; });
  input.addEventListener('pointerenter', paint); // the connected node's Image Use can change without notifying us
  input.addEventListener('pointerleave', leave);
  input.addEventListener('pointermove', event => {
    let rect;
    const mark = event.buttons ? null : [...ink.querySelectorAll('mark')].find(item => rect = [...item.getClientRects()].find(r =>
      event.clientX >= r.left && event.clientX <= r.right && event.clientY >= r.top && event.clientY <= r.bottom));
    if (mark === over || (!mark && !over)) return;
    leave();
    if (!mark) return;
    over = mark;
    const found = picture(Number(mark.dataset.picture));
    show({ src: found.src, name: `${mark.textContent} ${found.name}` }, rect);
  });
  const observer = new ResizeObserver(layout);
  observer.observe(input);
  paint();
  return { paint, destroy() { observer.disconnect(); leave(); } };
}