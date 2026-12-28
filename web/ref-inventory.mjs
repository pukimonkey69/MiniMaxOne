// Paths are relative to ComfyUI input/ in v2, and input/Characters/ in v1.
// Segment lists are 1-based. null means all (including future segments), [] means none.
const SLOTS = ['head', 'hand', 'body', 'foot'];
const DRAG_TYPE = 'application/x-minimax-one-inventory';
const STYLE_ID = 'mm1-ref-inventory-style';
const uid = () => globalThis.crypto?.randomUUID?.() ?? `ri-${Date.now()}-${Math.random().toString(36).slice(2)}`;
const basename = path => path.split('/').at(-1);
const text = value => typeof value === 'string' ? value : '';
const assigned = (item, number) => item.enabled && (item.segments === null || item.segments.includes(number));
const category = name => ({id:uid(), name, images:[]});
const character = name => ({id:uid(), name, enabled:true, description:'', segments:null,
  categories:['Portrait', 'Outfit'].map(category)});
const reference = path => ({id:uid(), path, enabled:true, description:'', segments:null});

function validPath(path) {
  if (typeof path !== 'string' || path.length > 1024 || /[\\:<>"|?*\u0000-\u001f]/.test(path)) return false;
  const parts = path.split('/');
  return parts.every(part => part && part === part.trim() && !part.endsWith('.') &&
      !/^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$/i.test(part.split('.')[0].trimEnd()))
    && !parts.at(-1).includes('..') && /\.(?:png|jpe?g|webp|bmp|gif|tiff?)$/i.test(path);
}

export function normalizeRefInventory(raw) {
  if (raw?.version === 1 && Array.isArray(raw.loadouts)) {
    const loadouts = Array.from({length:3}, (_, i) => {
      const row = raw.loadouts[i];
      return Object.fromEntries(SLOTS.filter(key => validPath(row?.[key])).map(key => [key, row[key]]));
    });
    return raw.enabled === false || loadouts.some(row => Object.keys(row).length)
      ? {version:1, loadouts, ...(raw.enabled === false ? {enabled:false} : {})} : undefined;
  }
  if (raw?.version !== 2 || !Array.isArray(raw.characters)) return undefined;
  const used = new Set();
  function id(item) {
    const key = text(item.id);
    const value = key && !used.has(key) ? key : uid();
    used.add(value);
    return value;
  }
  const objects = a => Array.isArray(a) ? a.filter(x => x && typeof x === 'object' && !Array.isArray(x)) : [];
  function fields(item) {
    const values = item.segments;
    return {id:id(item), enabled:item.enabled !== false, description:text(item.description),
      segments:values == null ? null : Array.isArray(values)
        ? [...new Set(values.filter(n => Number.isInteger(n) && n > 0 && n <= 64))].sort((a,b) => a-b) : []};
  }
  return {version:2, enabled:raw.enabled !== false, characters:objects(raw.characters).map((person,i) => ({
    ...fields(person), name:text(person.name).trim() || `Character ${i+1}`,
    categories:objects(person.categories).map((group,j) => ({
      id:id(group), name:text(group.name).trim() || `Category ${j+1}`,
      images:objects(group.images).filter(image => validPath(image.path)).map(image => ({
        ...fields(image), path:image.path, ...(image.legacy === true ? {legacy:true} : {})
      }))
    }))
  }))};
}

// Deterministic IDs let an in-flight upload target the correct row during a legacy edit.
function editable(value) {
  if (value?.version === 2) return value;
  return {version:2, enabled:value?.enabled !== false, characters:(value?.loadouts ?? []).map((row, i) => ({
    id:`ref-${i+1}`, name:`Ref ${i+1}`, enabled:true, description:'', segments:null,
    categories:SLOTS.map(slot => ({id:`ref-${i+1}-${slot}`, name:slot[0].toUpperCase()+slot.slice(1),
      images:row[slot] ? [{id:`ref-${i+1}-${slot}-image`, path:`Characters/${row[slot]}`, enabled:true,
        description:'', segments:null, legacy:true}] : []}))
  }))};
}

function el(tag, name, label) {
  const node = document.createElement(tag);
  if (name) node.className = `mm1-ri-${name}`;
  if (label != null) node.textContent = label;
  return node;
}
function button(label, action, title = label, name = '') {
  const b = el('button', name, label);
  b.type = 'button'; b.title = title; b.setAttribute('aria-label', title);
  b.addEventListener('click', action);
  return b;
}
function scope(node) {
  for (const type of ['click','dblclick','pointerdown','pointerup','keydown','keyup','contextmenu','wheel',
    'dragstart','dragend','dragover','dragenter','dragleave','drop','paste','input','change']) {
    node.addEventListener(type, event => {
      if (type === 'dragover' || type === 'drop') event.preventDefault();
      event.stopPropagation();
    });
  }
}
function installStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const link = el('link'); link.id = STYLE_ID; link.rel = 'stylesheet';
  link.href = new URL('./ref-inventory.css?v=inventory-3',import.meta.url).href;
  document.head.append(link);
}
function removeFrom(array,item) {
  const i = array.indexOf(item);
  if (i !== -1) array.splice(i,1);
}
function imageEntries(data) {
  return data.characters.flatMap(person => person.categories.flatMap(group =>
    group.images.map(image => ({person,group,image}))));
}
const activeEntries = (data,number) => data.enabled
  ? imageEntries(data).filter(x=>assigned(x.person,number)&&assigned(x.image,number)) : [];
export const activeInventoryPaths = (raw,number) =>
  activeEntries(editable(normalizeRefInventory(raw)),number).map(x=>x.image.path);
function uploadPath(result) {
  if (result?.type && result.type !== 'input') throw Error('Not an input file');
  const path = [text(result?.subfolder).replaceAll('\\','/'),text(result?.name)].filter(Boolean).join('/');
  if (!validPath(path) || !result?.name) throw Error('Invalid upload response');
  return path;
}

export function mountRefInventory(host, {read,commit,toggle,fetchCatalogue,apiURL,commitInventory,
    uploadImage,getSegmentCount = () => 1,getActiveSegment = () => 1,
    getOtherImageCount = () => 0}) {
  installStyle();
  const dock = el('section','dock'), content = el('div','content'), status = el('div','status');
  status.setAttribute('role','status'); dock.setAttribute('aria-label','Ref Inventory');
  dock.append(status,content); host.append(dock); scope(dock);
  let selectedPerson, activeDialog, drag, destroyed = false, writing = false, signature, data, legacy;
  let current = 1, count = 1, pending = 0, lifecycle = new AbortController();
  const chosen = new Set();
  let large, numbers = new Map();
  function message(value) { status.textContent = value; }
  function view(path,preview) {
    const parts = path.split('/'), filename = parts.pop();
    const query = new URLSearchParams({filename, subfolder:parts.join('/'), type:'input'});
    if (preview) query.set('preview','webp;80');
    return apiURL(`/view?${query}`);
  }
  function picture(path,preview=true) {
    const img = el('img','thumb'); img.alt = basename(path); img.draggable = false;
    if (preview) img.loading = 'lazy';
    img.addEventListener('error', () => {
      img.replaceWith(el('span','missing',`Unavailable · ${basename(path)}`));
    },{once:true});
    img.src = view(path,preview);
    return img;
  }
  function closeModal(restore=true) {
    if (!activeDialog) return;
    const {dialog,abort,launcher} = activeDialog;
    activeDialog = undefined; abort.abort(); dialog.close(); dialog.remove();
    if (restore && launcher?.isConnected) launcher.focus({preventScroll:true});
  }
  function dismiss(restore=true) {
    closeModal(restore); lifecycle.abort(); lifecycle = new AbortController();
    pending = 0; drag = undefined; selectedPerson = undefined;
    large?.close(); chosen.clear(); signature = undefined; message('');
  }
  function modal(title,launcher) {
    closeModal(false);
    const dialog = el('dialog','dialog'), abort = new AbortController(), header = el('div','row');
    dialog.setAttribute('aria-label',title); scope(dialog);
    const close = button('×',()=>closeModal(),'Close');
    header.append(el('strong','grow',title),close); dialog.append(header);
    dialog.addEventListener('cancel',e=>{ e.preventDefault(); closeModal(); });
    dialog.addEventListener('close',()=>{ if (activeDialog?.dialog===dialog) closeModal(); });
    dialog.addEventListener('click',e=>{ if (e.target===dialog) {
      const r=dialog.getBoundingClientRect();
      if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) closeModal();
    }});
    activeDialog = {dialog,abort,launcher}; document.body.append(dialog); dialog.showModal(); close.focus();
    return {dialog,signal:abort.signal};
  }
  // Everything rarely needed about one image lives here, not on its card.
  function details(person,group,image,launcher) {
    const {dialog} = modal(basename(image.path),launcher), controls = el('div','content');
    function render() {
      const row = el('div','row');
      moveControls(row,group.images,image,'image',render);
      row.append(switchFor(image,'Enable image',render),el('span','grow'),button('Remove from inventory',()=>{
        removeFrom(group.images,image); chosen.delete(image.id); closeModal(); save();
      },'Remove from inventory, keeping the file','remove'));
      controls.replaceChildren(edit(image,'description',image.legacy?'Description · blank uses legacy sidecar':'Image description'),
        segmentPicker(image,render),row);
    }
    render();
    dialog.append(picture(image.path,false),el('span','muted',`${person.name} / ${group.name} · ${image.path}`),controls);
  }
  // Move the live dock into a dialog and back, so both sizes share one state.
  function enlarge() {
    if (large) { large.close(); return; }
    const marker = document.createComment('ref-inventory');
    large = el('dialog','dialog mm1-ri-large'); large.setAttribute('aria-label','Ref Inventory'); scope(large);
    dock.replaceWith(marker); large.append(dock); document.body.append(large);
    large.addEventListener('close',()=>{ const dialog=large; large=undefined; marker.replaceWith(dock); dialog.remove(); if (!destroyed) draw(); });
    large.showModal(); draw();
  }
  function snapshot() {
    return JSON.stringify([read(),getActiveSegment(),getSegmentCount(),getOtherImageCount()]);
  }
  function refresh() {
    if (destroyed || writing) return;
    const next = snapshot();
    if (next === signature) return;
    const inventory = normalizeRefInventory(read());
    legacy = inventory?.version === 1;
    data = editable(inventory); signature = next;
    current = Math.max(1,Number(getActiveSegment()) || 1);
    count = Math.min(64,Math.max(current,Number(getSegmentCount()) || 1));
    const ids = new Set(imageEntries(data).map(entry => entry.image.id));
    for (const key of chosen) if (!ids.has(key)) chosen.delete(key);
    draw();
  }
  function save(repaint=true) {
    if (destroyed) return;
    const next = normalizeRefInventory(data);
    writing = true;
    try {
      if (commitInventory) commitInventory(next);
      else commit(null,next);
      if (read()?.version !== 2) throw Error('The planner does not support inventory v2. Update the planner frontend.');
      legacy = false; signature = snapshot();
    } catch (error) {
      signature = undefined; message(error.message); return;
    } finally { writing = false; if (!signature) refresh(); }
    if (repaint) draw();
  }
  function switchFor(item,title,after) {
    const b = button(item.enabled?'On':'Off',()=>{
      if (item===data && legacy && toggle) { toggle(!item.enabled); refresh(); return; }
      item.enabled = !item.enabled; save(); after?.();
    },title,'toggle');
    b.setAttribute('role','switch'); b.setAttribute('aria-checked',String(item.enabled));
    return b;
  }
  function edit(item,key,title,after) {
    const area = key==='description';
    const input = el(area?'textarea':'input','edit');
    input.setAttribute('aria-label',title); input.placeholder = title; input.value = item[key];
    if (area) input.rows=2;
    input.addEventListener('input',()=>{
      if (!area && !input.value.trim()) return;
      item[key] = input.value; save(false); after?.();
    });
    input.addEventListener('blur',()=>{ if (!area) input.value = item[key] = item[key].trim(); });
    return input;
  }
  function toggleSegment(item,number) {
    const all = Array.from({length:count},(_,i)=>i+1), next = new Set(item.segments ?? all);
    if (!next.delete(number)) next.add(number);
    item.segments = all.every(n=>next.has(n)) ? null : [...next].sort((a,b)=>a-b);
  }
  function segmentButtons(item,row,after,name='') {
    for (let n=1;n<=count;n++) {
      const b = button(String(n),()=>{ toggleSegment(item,n); save(); after?.(); },`Use ${name || 'it'} in segment ${n}`,'seg');
      b.setAttribute('aria-pressed',String(item.segments===null || item.segments.includes(n)));
      if (n===current) b.dataset.current='';
      row.append(b);
    }
    return row;
  }
  function segmentPicker(item,after) {
    const row = el('div','row'); row.append(el('span','muted','Use in segment'));
    segmentButtons(item,row,after,item.name);
    for (const [label,value] of [['All',null],['None',[]]]) {
      const b = button(label,()=>{ item.segments=value; save(); after?.(); },value?'Use in no segment':'Use in every segment, including new ones');
      b.setAttribute('aria-pressed',String(value ? item.segments?.length===0 : item.segments===null)); row.append(b);
    }
    return row;
  }
  function addTo(group,paths) {
    if (!data.characters.some(p=>p.categories.includes(group))) return false;
    group.images.push(...paths.map(reference)); save(); return true;
  }
  async function upload(group,files) {
    const batch = Array.from(files); if (!batch.length) return;
    const {signal} = lifecycle, paths=[], failures=[];
    pending++; message(`Uploading ${batch.length} image(s)…`);
    try {
      for (const file of batch) {
        if (signal.aborted) return;
        try {
          if (!validPath(file.name) || file.name.includes('/') || (file.type && !file.type.startsWith('image/'))) throw Error('Unsupported file');
          const form = new FormData();
          form.append('image',file,file.name); form.append('type','input');
          form.append('subfolder','Characters/MiniMaxOne'); form.append('overwrite','false');
          const response = await (uploadImage ? uploadImage(form,signal) : fetch(apiURL('/upload/image'),{method:'POST',body:form,signal}));
          if (!response.ok) throw Error(`HTTP ${response.status}`);
          paths.push(uploadPath(await response.json()));
        } catch (error) { failures.push(`${file.name}: ${error.message}`); }
      }
      if (signal.aborted || destroyed) return;
      const target = data.characters.flatMap(p=>p.categories).find(g=>g.id===group.id);
      if (!target) { message('Upload finished, but the original category no longer exists.'); return; }
      if (paths.length) addTo(target,paths);
      message(`${paths.length} added to ${target.name}. ${failures.join(' · ')}`);
    } finally { if (!signal.aborted && --pending>0) message(`${pending} upload batch(es) remaining…`); }
  }
  function chooseFiles(group) {
    const files = el('input'); files.type='file'; files.multiple=true;
    files.accept='.png,.jpg,.jpeg,.webp,.gif,.bmp,.tif,.tiff';
    files.addEventListener('change',()=>upload(group,files.files),{once:true}); files.click();
  }
  async function browse(person,group,launcher) {
    const {dialog,signal} = modal(`Characters / Add to ${group.name}`,launcher);
    const find=el('input','edit'),info=el('div','muted','Loading…'),folders=el('div','row'),list=el('div','gallery'),selected=new Set();
    find.type='search'; find.placeholder='Search image or folder';
    const add=button('Add selected',()=>{
      if (!selected.size) return;
      closeModal(); addTo(group,[...selected]);
    },'Add selected references','primary');
    add.disabled=true; dialog.append(find,folders,info,list,add);
    try {
      const response=await fetchCatalogue(signal); if (!response.ok) throw Error(`HTTP ${response.status}`);
      const result=await response.json(); if (signal.aborted) return;
      const paths=[...new Set(result.items.map(item=>item?.path).filter(validPath).map(p=>`Characters/${p}`))];
      const folderOf=path=>path.split('/').length>2?path.split('/')[1]:'';
      const names=[...new Set(paths.map(folderOf))].filter(Boolean), used=new Set(imageEntries(data).map(x=>x.image.path));
      // Start in the character's own folder when there is one.
      let folder=names.find(n=>n.toLowerCase()===person.name.toLowerCase()) ?? '';
      function filter() {
        folders.replaceChildren(...['',...names].map(name=>{
          const b=button(name||'All folders',()=>{ folder=name; filter(); });
          b.setAttribute('aria-pressed',String(name===folder)); return b;
        }));
        list.replaceChildren();
        for (const path of paths.filter(p=>(!folder||folderOf(p)===folder)&&p.toLowerCase().includes(find.value.toLowerCase()))) {
          const b=button('',()=>{
            if (selected.has(path)) selected.delete(path); else selected.add(path);
            b.setAttribute('aria-pressed',String(selected.has(path))); add.disabled=!selected.size;
            add.textContent=`Add selected (${selected.size})`;
          },path,'catalogue');
          b.append(picture(path),el('span','caption',path.slice(11)));
          if (used.has(path)) b.append(el('span','muted','Already in inventory')); b.setAttribute('aria-pressed',String(selected.has(path))); list.append(b);
        }
        info.textContent=`${list.childElementCount} images in input/Characters`;
      }
      find.oninput=filter; filter(); find.focus();
    } catch (error) { if (!signal.aborted) info.textContent=`Cannot load catalogue: ${error.message}`; }
  }
  function moveControls(row,items,item,label,after) {
    for (const [amount,mark] of [[-1,'←'],[1,'→']]) {
      const target = items.indexOf(item)+amount;
      const b = button(mark,()=>{
        removeFrom(items,item); items.splice(target,0,item); save(); after?.();
      },`Move ${label} ${amount<0?'earlier':'later'}`);
      b.disabled = target<0 || target>=items.length; row.append(b);
    }
  }
  function clearDrag() {
    drag = undefined;
    dock.querySelectorAll('.mm1-ri-over').forEach(node=>node.classList.remove('mm1-ri-over'));
  }
  function dropZone(node,group,image=null) {
    node.addEventListener('dragover',event=>{
      const types = event.dataTransfer?.types;
      if (!types?.includes('Files') && !(drag && types?.includes(DRAG_TYPE))) return;
      event.preventDefault(); event.stopPropagation();
      event.dataTransfer.dropEffect=drag?'move':'copy'; node.classList.add('mm1-ri-over');
    });
    node.addEventListener('dragleave',event=>{
      if (!node.contains(event.relatedTarget)) node.classList.remove('mm1-ri-over');
    });
    node.addEventListener('drop',event=>{
      event.preventDefault(); event.stopPropagation();
      const transfer=event.dataTransfer, internal=drag;
      clearDrag();
      if (transfer?.files.length) { upload(group,transfer.files); return; }
      if (!internal || transfer?.getData(DRAG_TYPE)!==internal || image?.id===internal) return;
      const moved = imageEntries(data).filter(x=>chosen.has(internal) ? chosen.has(x.image.id) : x.image.id===internal);
      if (!moved.length || moved.some(x=>x.image===image)) return;
      const after = image && event.clientX > node.getBoundingClientRect().left + node.getBoundingClientRect().width/2;
      for (const entry of moved) removeFrom(entry.group.images,entry.image);
      group.images.splice(image ? group.images.indexOf(image)+Number(after) : group.images.length,0,...moved.map(x=>x.image));
      chosen.clear(); save();
    });
  }
  function unusedReason(person,image) {
    if (!data.enabled) return 'Inventory off';
    if (!person.enabled) return `${person.name} is off`;
    if (!image.enabled) return 'Off';
    return `Not in Seg ${current}`;
  }
  function imageCard(person,group,image) {
    const card=el('div','image'), name=basename(image.path), number=numbers.get(image.id), foot=el('div','row');
    card.dataset.active=String(number!==undefined); card.dataset.selected=String(chosen.has(image.id));
    const check=el('input','check'); check.type='checkbox'; check.checked=chosen.has(image.id);
    check.setAttribute('aria-label',`Select ${name}`); check.title='Select for bulk actions';
    check.onchange=()=>{ if (check.checked) chosen.add(image.id); else chosen.delete(image.id); draw(); };
    const thumb=button('',()=>details(person,group,image,thumb),`Open ${name}: enlarge, describe, reorder`,'preview');
    thumb.append(picture(image.path),el('span','badge',number===undefined?unusedReason(person,image):`Picture ${number}`));
    thumb.draggable=true;
    thumb.ondragstart=event=>{
      drag=image.id; event.dataTransfer.setData(DRAG_TYPE,image.id); event.dataTransfer.effectAllowed='move';
    };
    thumb.ondragend=clearDrag; dropZone(card,group,image);
    const caption=el('span','caption mm1-ri-grow',name); caption.title=image.description || image.path;
    foot.append(caption,switchFor(image,`Enable ${name}`));
    card.append(thumb,check,foot);
    if (count>1) card.append(segmentButtons(image,el('div','segs'),undefined,name));
    return card;
  }
  function showCategory(person,group) {
    const panel=el('section','category'), header=el('div','row');
    header.append(edit(group,'name','Category name'),button('+ Upload',()=>chooseFiles(group),'Upload images to ComfyUI input/Characters/MiniMaxOne','primary'));
    if (fetchCatalogue) header.append(button('Browse',e=>browse(person,group,e.currentTarget),'Pick from input/Characters'));
    if (chosen.size) header.append(button('Move selected here',()=>{
      const moved=imageEntries(data).filter(x=>chosen.has(x.image.id));
      for (const entry of moved) removeFrom(entry.group.images,entry.image);
      group.images.push(...moved.map(entry=>entry.image)); chosen.clear(); save();
    }));
    header.append(el('span','grow'));
    moveControls(header,person.categories,group,'category');
    header.append(button('×',()=>{
      if (group.images.length && !window.confirm(`Remove ${group.name} and ${group.images.length} reference(s)? Source files are kept.`)) return;
      for (const image of group.images) chosen.delete(image.id);
      removeFrom(person.categories,group); save();
    },'Remove category','remove'));
    panel.append(header);
    if (group.images.length) {
      const grid=el('div','images');
      for (const image of group.images) grid.append(imageCard(person,group,image));
      panel.append(grid);
    } else panel.append(el('div','drop','Drop images here'));
    dropZone(panel,group);
    return panel;
  }
  function bulkBar(entries) {
    const bar=el('div','row mm1-ri-bulk'), picked=entries.filter(x=>chosen.has(x.image.id));
    const apply=change=>()=>{ for (const entry of picked) change(entry); save(); };
    bar.append(el('strong','',`${picked.length} selected`),
      button('Turn on',apply(x=>{x.image.enabled=true;})),button('Turn off',apply(x=>{x.image.enabled=false;})),
      button(`Only Seg ${current}`,apply(x=>{x.image.segments=[current];}),`Use selected images only in segment ${current}`),
      button('All segments',apply(x=>{x.image.segments=null;})),
      button('Remove',()=>{ for (const {group,image} of picked) removeFrom(group.images,image); chosen.clear(); save(); },
        'Remove selected references, keeping the files','remove'),
      button('Clear selection',()=>{ chosen.clear(); draw(); }));
    return bar;
  }
  function draw() {
    // A redraw replaces every control, so put keyboard focus back where it was.
    const focused=dock.contains(document.activeElement) ? document.activeElement.getAttribute('aria-label') : null;
    const people=data.characters, selected=people.find(p=>p.id===selectedPerson) ?? people[0];
    selectedPerson=selected?.id;
    const entries=imageEntries(data), others=getOtherImageCount();
    // Same order as the encoder: Image Bin and connected frame first, then the inventory.
    const active=activeEntries(data,current);
    numbers=new Map(active.map((x,i)=>[x.image.id,others+i+1]));
    const total=others+active.length, heading=el('div','row');
    const meter=el('span',total>9?'warn':'muted',`Seg ${current}: ${total} of 9 images${others?` (${others} from Image Bin / frame)`:''}${total>9?' · turn some off':''}`);
    heading.append(el('strong','','Ref Inventory'),switchFor(data,'Enable Ref Inventory'),meter,el('span','grow'),
      button(large?'Close large view':'Large view ⤢',enlarge));
    const tabs=el('div','people'); let selectedLabel;
    for (const person of people) {
      const label=el('span','caption',person.name), own=entries.filter(x=>x.person===person);
      const launch=button('',()=>{selectedPerson=person.id; draw();},`Show ${person.name}`,'launch');
      const first=own[0]?.image;
      if (first) launch.append(picture(first.path));
      if (person===selected) selectedLabel=label;
      launch.append(label,el('span','muted',`${own.filter(x=>numbers.has(x.image.id)).length}/${own.length}`));
      launch.setAttribute('aria-pressed',String(person===selected)); launch.dataset.off=String(!person.enabled);
      tabs.append(launch);
    }
    tabs.append(button('+ Character',()=>{
      const newPerson=character(`Character ${people.length+1}`);
      selectedPerson=newPerson.id; people.push(newPerson); save();
      const field=content.querySelector('[aria-label="Character name"]'); field?.focus(); field?.select();
    },'Add character','primary'));
    const fragment=document.createDocumentFragment(); fragment.append(heading,tabs);
    if (chosen.size) fragment.append(bulkBar(entries));
    if (!selected) fragment.append(el('div','muted','Add a character, then upload or browse for images.'));
    else {
      const row=el('div','row');
      row.append(switchFor(selected,`Enable ${selected.name}`),edit(selected,'name','Character name',()=>{selectedLabel.textContent=selected.name;}));
      moveControls(row,people,selected,'character');
      row.append(button('×',()=>{
        if (selected.categories.some(g=>g.images.length) && !window.confirm(`Remove ${selected.name} and its references? Source files are kept.`)) return;
        for (const {person,image} of entries) if (person===selected) chosen.delete(image.id);
        removeFrom(people,selected); selectedPerson=undefined; save();
      },'Remove character','remove'));
      if (count>1) row.append(segmentPicker(selected));
      fragment.append(row,edit(selected,'description','Character description'));
      for (const group of selected.categories) fragment.append(showCategory(selected,group));
      fragment.append(button('+ Category',()=>{
        selected.categories.push(category(`Category ${selected.categories.length+1}`)); save();
        const field=Array.from(content.querySelectorAll('[aria-label="Category name"]')).at(-1);
        field?.focus(); field?.select();
      },'Add category'));
    }
    content.replaceChildren(fragment);
    if (focused) [...content.querySelectorAll('[aria-label]')].find(node=>node.getAttribute('aria-label')===focused)?.focus({preventScroll:true});
  }
  dock.addEventListener('pointerenter',refresh); // a connected frame node can change without notifying us
  refresh();
  return {refresh,dismiss,destroy(){destroyed=true; dismiss(false); dock.remove();}};
}

