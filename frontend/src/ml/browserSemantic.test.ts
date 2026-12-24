import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { BrowserSemanticEngine } from './browserSemantic';
class FakeWorker {
 static instances: FakeWorker[]=[];
 onmessage: ((event: MessageEvent<Record<string,unknown>>)=>void)|null=null;
 onerror: ((event: ErrorEvent)=>void)|null=null;
 postMessage=vi.fn();terminate=vi.fn();
 constructor(){FakeWorker.instances.push(this)}
 reply(data:Record<string,unknown>){this.onmessage?.({data} as MessageEvent<Record<string,unknown>>)}
}
beforeEach(()=>{FakeWorker.instances=[];vi.stubGlobal('Worker',FakeWorker)});
afterEach(()=>vi.unstubAllGlobals());
it('terminates a blocked inference immediately and rejects pending calls',async()=>{
 const engine=new BrowserSemanticEngine();const loading=engine.loadModel();
 const rejected=expect(loading).rejects.toThrow('cancelled');
 await engine.cancel();await rejected;
 expect(FakeWorker.instances[0].terminate).toHaveBeenCalledTimes(1);
 const next=engine.loadModel();const worker=FakeWorker.instances[1];
 worker.reply({id:worker.postMessage.mock.calls[0][0].id,type:'ready',backend:'wasm'});
 await expect(next).resolves.toMatchObject({backend:'wasm'});
});
it('passes optional caching explicitly and reports measured progress',async()=>{
 const engine=new BrowserSemanticEngine();const progress=vi.fn();
 const indexing=engine.indexChunks('root',[],progress,undefined,true);const worker=FakeWorker.instances[0];
 const request=worker.postMessage.mock.calls[0][0];expect(request.persistent).toBe(true);
 worker.reply({id:request.id,type:'index_progress',done:2,total:4,etaMs:1234,reused:1,backend:'wasm'});
 expect(progress).toHaveBeenCalledWith(expect.objectContaining({done:2,total:4,etaMs:1234,reused:1}));
 worker.reply({id:request.id,type:'indexed',count:4});await expect(indexing).resolves.toBe(4);
});
it('can clear persisted vectors without loading a model',async()=>{
 const engine=new BrowserSemanticEngine();const clear=engine.clear();const worker=FakeWorker.instances[0];
 expect(worker.postMessage.mock.calls[0][0].type).toBe('clear');
 worker.reply({id:worker.postMessage.mock.calls[0][0].id,type:'cleared'});await clear;
});
it('releases a failed worker and allows a clean retry',async()=>{
 const engine=new BrowserSemanticEngine();const load=engine.loadModel();const failed=expect(load).rejects.toThrow('crashed');
 FakeWorker.instances[0].onerror?.({message:'crashed'} as ErrorEvent);await failed;
 expect(FakeWorker.instances[0].terminate).toHaveBeenCalled();
 const retry=engine.loadModel();const worker=FakeWorker.instances[1];
 worker.reply({id:worker.postMessage.mock.calls[0][0].id,type:'ready'});await retry;
});
