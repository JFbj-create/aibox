import test from 'node:test';
import assert from 'node:assert/strict';
import {recoveryCandidates,basaltKvCapacity,isKvMemoryFailure} from '../server/basalt-memory.mjs';

test('actual elastic KV capacity is distinct from the advertised context and honors each GPU',()=>{
 assert.equal(basaltKvCapacity({engine:{max_context:131072,kv_room:'cuda0:306184192:30464'}}),30464);
 assert.equal(basaltKvCapacity({engine:{kv_room:'cuda0:99999:131072,cuda1:99999:65536'}}),65536);
 assert.equal(basaltKvCapacity({engine:{max_context:131072,kv_resident:20480,kv_room:'cuda0:0:0'}}),131072);
 assert.equal(basaltKvCapacity({engine:{max_context:131072}}),null);
 assert.ok(isKvMemoryFailure('--kv-pool 4096 needs 76 MiB of KV, 68 MiB available; limit is --kv-pool 3752'));
 const candidate={engine:'basalt',context:131072,label:'current',values:{kv:'nvfp4',spec:8,prefill:8192}};
 const noDraft=recoveryCandidates(candidate,{architecture:'qwen4exp'}).find(row=>row.values.spec===0);
 assert.ok(noDraft);assert.equal(noDraft.values.kv,'nvfp4');assert.equal(noDraft.context,131072);
});

test('KV exhaustion can benchmark supported host backing without truncating 256K or lowering precision',()=>{
 const baseline={engine:'basalt',context:262144,label:'baseline',values:{kv:'int8',spec:8,prefill:8192,ram_reserve_mib:0}};
 const before=structuredClone(baseline);
 const rows=recoveryCandidates(baseline,{architecture:'qwen4exp'});
 const hybrid=rows.find(row=>row.values.kv_resident===20480);
 assert.ok(hybrid);
 assert.equal(hybrid.context,262144);
 assert.equal(hybrid.values.kv,'int8');
 assert.equal(hybrid.values.spec,0);
 assert.equal(hybrid.values.ram_reserve_mib,2048);
 assert.equal(hybrid.values.checkpoint_pool_mib,512);
 assert.deepEqual(baseline,before);
 for(const patch of [{engine:'llama.cpp'},{context:8192},{values:{kv:'nvfp4'}},{values:{kv:'int8',kv_resident:20480}}]){
  assert.ok(!recoveryCandidates({...baseline,...patch},{architecture:'qwen4exp'}).some(row=>/容量恢复/.test(row.label)));
 }
 assert.ok(!recoveryCandidates(baseline,{architecture:'museglimmer'}).some(row=>row.values.kv_resident));
});
