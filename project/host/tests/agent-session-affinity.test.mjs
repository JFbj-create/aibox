import assert from 'node:assert/strict';
import test from 'node:test';
import http from 'node:http';
import { once } from 'node:events';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
import { localSessionModel, apply } from '../server/agent/plugins/strata-context.mjs';

test('the real adapter model lookup gains local affinity without mutating remote defaults', async () => {
  const original = Object.freeze({ id: 'model', compat: Object.freeze({ supportsStore: false }), contextWindow: 32768 });
  const adapter = { modelOf:()=>original, async *streamWithSnapshot(o,s) { yield this.modelOf(s,o.provider,o.model); } };
  const llm = { adapters: new Map([['strata-local~s0', { adapter }]]), prepareCall: async()=>({}) };
  apply({llm, inject:()=>{}});
  await llm.prepareCall({provider:'strata-local~s0'});
  const [model] = await Array.fromAsync(adapter.streamWithSnapshot({provider:'strata-local~s0',model:'model'},{}));
  assert.equal(model.compat.sendSessionAffinityHeaders,true);
  assert.equal(model.compat.sessionAffinityFormat,'openrouter');
  assert.equal(original.compat.sendSessionAffinityHeaders,undefined);
  assert.equal(localSessionModel(original,'api-remote'),original);
});

test('paged Basalt streams progress to the owning chat without modifying SSE or other engines', async t => {
  const events = [], bodies = [];
  const payload = 'data: {"prompt_progress":{"total":300000,"processed":215000,"cache":210000}}\n\ndata: [DONE]\n\n';
  const upstream = http.createServer(async (req,res) => {
    let data = ''; for await (const chunk of req) data += chunk;
    bodies.push(JSON.parse(data));
    res.writeHead(200,{'content-type':'text/event-stream'});
    res.write(payload.slice(0,18)); res.end(payload.slice(18));
  });
  upstream.listen(0,'127.0.0.1'); await once(upstream,'listening');
  const instance = {id:'slot',engine:'basalt',contextCapacity:{placement:'gpu-first-host'}};
  const proxy = createLlmProxy({targetOf:()=> 'http://127.0.0.1:' + upstream.address().port + '/v1',
    samplingNow:()=>null, instanceOf:()=>instance, sessionOf:id=>'chat-'+id, onProgress:(...args)=>events.push(args)});
  const server = http.createServer((req,res)=>proxy(req,res,'strata-local~s0','/v1/chat/completions'));
  server.listen(0,'127.0.0.1'); await once(server,'listening');
  t.after(()=>{server.closeAllConnections();server.close();upstream.closeAllConnections();upstream.close();});
  for (const id of ['a','b','other']) {
    if (id==='other') instance.engine = 'strata';
    const response=await fetch('http://127.0.0.1:'+server.address().port,{method:'POST',headers:{'x-session-id':id},
      body: JSON.stringify({stream:true,messages:[{role:'user',content:'hello'}]})});
    assert.equal(await response.text(),payload);
  }
  assert.deepEqual(bodies.map(b=>b.return_progress),[true,true,undefined]);
  assert.deepEqual(events.map(([chat,slot,p])=>[chat,slot,p.processed]),[['chat-a','slot',215000],['chat-b','slot',215000]]);
});

test('successive agent requests map to the same chat; distinct chats remain isolated', async t => {
  const received=[];
  const upstream=http.createServer(async(req,res)=>{
    let body=''; for await (const chunk of req) body+=chunk;
    received.push({headers:req.headers,body:JSON.parse(body)});
    res.writeHead(200,{'content-type':'application/json'});res.end('{}');
  });
  upstream.listen(0,'127.0.0.1');await once(upstream,'listening');
  const proxy=createLlmProxy({targetOf:()=>`http://127.0.0.1:${upstream.address().port}/v1`,samplingNow:()=>null,
    sessionOf:id=>({'harness-a':'chat-a','harness-b':'chat-b'}[id]??id)});
  const server=http.createServer((req,res)=>proxy(req,res,'strata-local~s0','/v1/chat/completions'));
  server.listen(0,'127.0.0.1');await once(server,'listening');
  t.after(()=>{server.closeAllConnections();server.close();upstream.closeAllConnections();upstream.close();});
  const payload={model:'local',messages:[{role:'user',content:'hello'}],stream:false};
  for(const id of ['harness-a','harness-b','harness-a']) {
    const response=await fetch(`http://127.0.0.1:${server.address().port}`,{method:'POST',headers:{'content-type':'application/json','x-session-id':id},body:JSON.stringify(payload)});
    assert.equal(response.status,200);await response.text();
  }
  assert.deepEqual(received.map(r=>r.headers['x-session-id']),['chat-a','chat-b','chat-a']);
  assert.ok(received.every(r=>r.headers['x-session-conversations']==='1'));
  assert.deepEqual(received[0].body.messages,payload.messages);
});
