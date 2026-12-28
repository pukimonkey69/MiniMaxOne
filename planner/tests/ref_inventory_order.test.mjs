import assert from 'node:assert/strict';
import {activeInventoryPaths} from '../../web/ref-inventory.mjs';
// Same rows and order as ref_inventory.selected() in Python, whichever character is on screen.
const image=(path,extra={})=>({path,enabled:true,segments:null,...extra});
const person=(images,extra={})=>({name:'x',enabled:true,segments:null,categories:[{name:'c',images}],...extra});
const inventory={version:2,enabled:true,characters:[
  person([image('a.png'),image('off.png',{enabled:false}),image('two.png',{segments:[2]})]),
  person([image('hidden.png')],{enabled:false}),
  person([image('b.png')],{segments:[1]}),
]};
assert.deepEqual(activeInventoryPaths(inventory,1),['a.png','b.png']);
assert.deepEqual(activeInventoryPaths(inventory,2),['a.png','two.png']);
assert.deepEqual(activeInventoryPaths({...inventory,enabled:false},1),[]);
assert.deepEqual(activeInventoryPaths(undefined,1),[]);
assert.deepEqual(activeInventoryPaths({version:1,loadouts:[{body:'b.png',head:'h.png'},{},{}]},1),['Characters/h.png','Characters/b.png']);
console.log('Ref Inventory picture order: PASS');
