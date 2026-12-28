import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {createWindows} from '../../web/segment_windows.mjs';
const source=fs.readFileSync(new URL('../../web/minimax_h3_timeline_director.js',import.meta.url),'utf8');
const code=source.slice(source.indexOf('function emptyState()'),source.indexOf('function viewURL('));
const context=vm.createContext({createWindows,MAX_SEGMENT_IMAGES:9,MAX_SEGMENT_AUDIOS:3,
  num:(value,fallback=0)=>Number.isFinite(Number(value))?Number(value):fallback,
  clamp:(v,lo,hi)=>Math.max(lo,Math.min(hi,v))});
vm.runInContext(code,context);
assert.equal(context.emptyState().secondPassSharpness,1);
assert.equal(context.normalizeState({secondPass:true,secondPassModel:'old_3d.pth',secondPassHighSteps:2}).secondPassSharpness,1);
for(const tier of [1,2,3,4,5,6]){
  const state=context.normalizeState({secondPass:true,secondPassSharpness:tier,secondPassHighSteps:2});
  const restored=context.normalizeState(JSON.parse(JSON.stringify(state)));
  assert.equal(restored.secondPassSharpness,tier);
  assert.equal(restored.secondPassHighSteps,2);
}
assert.equal(context.normalizeState({secondPassSharpness:99}).secondPassSharpness,6);
assert.equal(context.normalizeState({secondPassSharpness:-3}).secondPassSharpness,1);
console.log('H3 2D planner serialization/defaults/bounds: PASS');
