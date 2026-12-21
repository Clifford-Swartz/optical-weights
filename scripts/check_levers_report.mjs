// Runs the report's actual control code against its embedded precomputed data.
// No browser/user-session automation and no network access.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const out=path.join(root,'reports/system_levers');
const html=fs.readFileSync(path.join(out,'index.html'),'utf8');
const data=html.match(/<script id="study-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=fs.readFileSync(path.join(out,'widget.js'),'utf8');
assert(!/<script[^>]+src=/.test(html));
assert(!/<(?:img|iframe)[^>]+src="https?:/.test(html));
assert(!html.includes('href="/levers/'));
const defaults={width:'4096',banks:'8',readers:'same',fan:'1',rails:'1',cycle:'1',digital:'5',loss:'3'};
const nodes=Object.fromEntries(Object.entries(defaults).map(([id,value])=>[id,{value,addEventListener(){}}]));
nodes['study-data']={textContent:data};
for(const id of ['array-count','det-count','opt-time','token-rate','calc-detail','calc-power'])nodes[id]={textContent:''};
const sandbox={document:{getElementById(id){assert(nodes[id],`Unknown control ${id}`);return nodes[id];},querySelectorAll(){return [];}},JSON,Math,Error};
vm.createContext(sandbox);vm.runInContext(js,sandbox);
function set(values){for(const [k,v] of Object.entries(values))nodes[k].value=String(v);sandbox.update();}
set({width:4096,banks:1,readers:'one',fan:1,rails:1,cycle:1,digital:0});
assert.equal(nodes['array-count'].textContent,'342');assert.equal(nodes['opt-time'].textContent,'5.248 ms');
set({banks:8});assert.equal(nodes['opt-time'].textContent,'5.248 ms');
set({readers:'same'});assert.equal(nodes['opt-time'].textContent,'0.770 ms');
set({banks:1,readers:'four',fan:4});assert.equal(nodes['opt-time'].textContent,'2.547 ms');
let cases=0;
for(const width of [256,576,1024,2048,4096])for(const banks of [1,2,4,8,16,32])for(const readers of ['one','same','four'])for(const fan of [1,4])for(const rails of [1,2])for(const cycle of [1,10,100])for(const digital of [0,1,5,10,50])for(const loss of [0,3,6,12]){
 set({width,banks,readers,fan,rails,cycle,digital,loss});
 for(const id of ['array-count','det-count','opt-time','token-rate','calc-power'])assert(!/NaN|undefined|Infinity/.test(nodes[id].textContent));
 cases++;
}
const xml=fs.readFileSync(path.join(out,'physics-tests.xml'),'utf8');
const suite=xml.match(/<testsuite\b[^>]*>/)[0];
const attr=k=>Number(suite.match(new RegExp(`${k}="([^"]+)"`))[1]);
assert.equal(attr('failures'),0);assert.equal(attr('errors'),0);
const sha=x=>crypto.createHash('sha256').update(x).digest('hex');
const result={physics_tests_passed:attr('tests'),physics_tests_failed:0,widget_combinations_checked:cases,
 external_runtime_assets:0,hardware_measurements:0,ui_validation:'Control logic executed in Node VM; native browser and phone rendering not verified.',
 physics_test_command:'scripts/wsl python -m pytest -q tests/test_sharing.py tests/test_levers.py tests/test_measurement.py tests/test_hybrid_input.py tests/test_buildability.py tests/test_tolerances.py tests/test_candidate.py tests/test_projection.py tests/test_edge_fast.py tests/test_batch_glass.py tests/test_analog_accum.py tests/test_layer_tiles.py tests/test_plate_layout.py tests/test_tile_array.py tests/test_shared_module.py tests/test_module_assay.py tests/test_source_routing.py tests/test_packed_layer.py tests/test_packed_runtime.py tests/test_streamed_module.py tests/test_separable_fft.py tests/test_stacked_layer.py tests/test_machine_budget.py',
 source_sha256:{widget:sha(js),embedded_schedule:sha(data),physics_junit:sha(xml)},
 created_utc:new Date().toISOString()};
fs.writeFileSync(path.join(out,'validation.json'),JSON.stringify(result,null,2));
console.log(JSON.stringify(result));
