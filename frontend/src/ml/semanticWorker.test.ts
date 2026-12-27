import { afterEach, beforeEach, expect, it, vi } from 'vitest';
const mocks=vi.hoisted(()=>({pipeline:vi.fn(),read:vi.fn(),write:vi.fn(),clear:vi.fn()}));
vi.mock('./vectorCache',()=>({readVectorCache:mocks.read,writeVectorCache:mocks.write,clearVectorCache:mocks.clear}));
vi.mock('@huggingface/transformers',()=>({
 env:{backends:{onnx:{wasm:{}}}}, pipeline:mocks.pipeline,
 Tensor:class { constructor(public type:string,public data:BigInt64Array,public dims:number[]){} dispose(){} },
 mean_pooling:(tensor:unknown)=>tensor,
}));
const chunk={id:'a',path:'a.ts',kind:'function',name:'a',start_line:1,end_line:2,text:'return 1'};
let requests: (data: Record<string,unknown>)=>Promise<Record<string,unknown>>;
let model: ReturnType<typeof vi.fn>;
let extractor: ReturnType<typeof vi.fn>;
let tokenizer: ReturnType<typeof vi.fn>;
let events: Record<string,unknown>[];
afterEach(()=>{vi.unstubAllGlobals();self.onmessage=null});
beforeEach(async()=>{
 // Use the runtime's real WebCrypto SHA-256 digest (do not mock with a partial byte hash).
 vi.resetModules();vi.clearAllMocks();
 mocks.read.mockResolvedValue(null);mocks.write.mockResolvedValue(undefined);mocks.clear.mockResolvedValue(undefined);
 events=[];let next=1;
 const listeners=new Map<number,(data:Record<string,unknown>)=>void>();
 vi.stubGlobal('postMessage',(data:Record<string,unknown>)=>{events.push(data);if(!['progress','index_progress'].includes(String(data.type)))listeners.get(Number(data.id))?.(data)});
 const tensor=(count:number)=>({data:new Float32Array(count*384).fill(.1),dims:[count,384],normalize(){return this},dispose:vi.fn()});
 model=vi.fn(async(inputs:Record<string,{dims:number[]}>)=>({last_hidden_state:tensor(inputs.input_ids.dims[0])}));
 tokenizer=Object.assign(vi.fn(()=>({input_ids:[101,42,102],attention_mask:[1,1,1],token_type_ids:[0,0,0]})),{pad_token_id:0,padding_side:'right'});
 extractor=Object.assign(vi.fn(async(input: string | string[])=>tensor(Array.isArray(input) ? input.length : 1)),{model,tokenizer,dispose:vi.fn()});
 mocks.pipeline.mockResolvedValue(extractor);
 await import('./semanticWorker');
 requests=data=>new Promise(resolve=>{const id=next++;listeners.set(id,resolve);self.onmessage?.({data:{...data,id}} as MessageEvent)});
});
it('reuses unchanged inputs, embeds changes, drops deletions and retains fresh metadata',async()=>{
 await requests({type:'index',root:'repo',chunks:[chunk,{...chunk,id:'b',path:'b.ts'}]});
 expect(mocks.pipeline).toHaveBeenCalledTimes(1);
 model.mockClear();tokenizer.mockClear();
 const repeat=await requests({type:'index',root:'repo',chunks:[{...chunk,start_line:7,text:chunk.text}]});
 expect(repeat.reused).toBe(1);expect(model).not.toHaveBeenCalled();
 const search=await requests({type:'search',root:'repo',query:'alpha',limit:10});
 expect((search.hits as {chunk:typeof chunk}[]).map(h=>h.chunk.start_line)).toEqual([7]);
 extractor.mockClear();await requests({type:'index',root:'repo',chunks:[{...chunk,text:'return 2'}]});expect(extractor).toHaveBeenCalledTimes(1);
 expect(mocks.read).not.toHaveBeenCalled();expect(mocks.write).not.toHaveBeenCalled();
});
it('deduplicates equal inputs without dropping chunks and scopes reuse by root',async()=>{
 const result=await requests({type:'index',root:'repo',chunks:[chunk,{...chunk,id:'duplicate'}]});
 expect(result.count).toBe(2);expect(result.embedded).toBe(1);expect(extractor).toHaveBeenCalledTimes(2);
 await requests({type:'index',root:'other',chunks:[chunk]});expect(mocks.pipeline).toHaveBeenCalledTimes(1);
});
it('treats storage failure as optional and emits real completed counts and ETA',async()=>{
 mocks.read.mockRejectedValue(new Error('denied'));mocks.write.mockRejectedValue(new Error('quota'));
 const result=await requests({type:'index',root:'repo',chunks:[chunk],persistent:true});
 expect(result.type).toBe('indexed');expect(result.cacheWarning).toContain('Could not save');
 const progress=events.filter(e=>e.type==='index_progress').at(-1)!;
 expect(progress.done).toBe(1);expect(progress.total).toBe(1);expect(progress.etaMs).toBe(0);
});
it('invalidates active results but retains reusable vectors until explicit clear',async()=>{
 await requests({type:'index',root:'repo',chunks:[chunk]});await requests({type:'invalidate'});
 expect((await requests({type:'search',root:'repo',query:'x',limit:1})).type).toBe('error');
 expect((await requests({type:'index',root:'repo',chunks:[chunk]})).reused).toBe(1);
 await requests({type:'clear'});expect(mocks.clear).toHaveBeenCalledTimes(1);
 expect((await requests({type:'index',root:'repo',chunks:[chunk]})).embedded).toBe(1);
});
it('serializes inference and prevents a cancelled job publishing an index',async()=>{
 let release!:()=>void;
 extractor.mockImplementationOnce(async()=>{await new Promise<void>(r=>release=r);return {data:new Float32Array(384).fill(.1),dispose(){}}});
 const index=requests({type:'index',root:'repo',chunks:[chunk]});
 await vi.waitFor(()=>expect(release).toBeTypeOf('function'));
 const clear=requests({type:'invalidate'});release();
 expect((await index).type).toBe('error');await clear;
 expect(events.some(e=>e.type==='indexed')).toBe(false);
});
it('keeps etaMs null before enough samples complete and prevents stale search results after invalidation',async()=>{
 await requests({type:'index',root:'repo',chunks:[chunk]});
 const midProgress=events.filter(e=>e.type==='index_progress' && Number(e.embedded)<12 && Number(e.done)<Number(e.total));
 expect(midProgress.every(e=>e.etaMs===null)).toBe(true);
 let releaseSearch!:()=>void;
 extractor.mockImplementationOnce(async()=>{await new Promise<void>(r=>releaseSearch=r);return {data:new Float32Array(384).fill(.1),dispose(){}}});
 const searching=requests({type:'search',root:'repo',query:'alpha',limit:5});
 await vi.waitFor(()=>expect(releaseSearch).toBeTypeOf('function'));
 const inv=requests({type:'invalidate'});releaseSearch();
 expect((await searching).type).toBe('error');await inv;
 expect(events.some(e=>e.type==='results')).toBe(false);
});
it('invalidates cached vectors when embed_meta changes and uses input-v2 identity',async()=>{
 await requests({type:'index',root:'repo',chunks:[chunk],persistent:true});
 expect(mocks.write).toHaveBeenCalledTimes(1);
 const firstId=(mocks.write.mock.calls[0][0] as {identity:string}).identity;
 expect(firstId).toBeTypeOf('string');
 // Unchanged chunk reuses cached vector.
 const reuse=await requests({type:'index',root:'repo',chunks:[chunk]});
 expect(reuse.reused).toBe(1);
 // Changing verified .d.ts doc metadata must trigger re-embedding.
 const updated=await requests({type:'index',root:'repo',chunks:[{...chunk,embed_meta:{doc:'Verified doc'}}]});
 expect(updated.embedded).toBe(1);
 expect(updated.reused).toBe(0);
 // Stale input-v1 snapshot must not be reused.
 mocks.read.mockResolvedValueOnce({identity:'legacy-input-v1-id',entries:[['k',new Float32Array(384).fill(0.2)]]});
 await requests({type:'clear'});
 const fresh=await requests({type:'index',root:'repo',chunks:[chunk],persistent:true});
 expect(fresh.embedded).toBe(1);
});
