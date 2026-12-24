import argparse,gzip,json
from pathlib import Path
parser=argparse.ArgumentParser(description='Import the unchanged Antigravity 94-query corpus, stripping machine-specific index metadata.')
parser.add_argument('scratch',type=Path)
parser.add_argument('--output',type=Path,default=Path('evaluation/phase22/corpus.json.gz'))
args=parser.parse_args()
primary=json.loads((args.scratch/'hybrid_bench_inputs_after.json').read_text(encoding='utf-8-sig'))
external=json.loads((args.scratch/'ext_5repo_inputs_after.json').read_text(encoding='utf-8-sig'))
fixture={'version':1,'queries':[],'repos':{}}
for name,r in {**primary['repos'],**external['repos']}.items():
 fixture['queries'].extend({**q,'repo':name} for q in r['queries'])
 fixture['repos'][name]={'payload':{'chunks':r['chunks']},'lexical':{k:{'hits':v if isinstance(v,list) else v['hits']} for k,v in r['lexical_results'].items()},'provenance':{k:r[k] for k in ['url','sha','subdir'] if k in r}}
assert len(fixture['queries'])==94
assert len(fixture['repos']['vyntra']['payload']['chunks'])==1679
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_bytes(gzip.compress(json.dumps(fixture,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
for name in external['repos']:
 repo=args.scratch/'ext_repos'/name
 for file in repo.iterdir():
  if file.name.lower() in ('license','license.md','license.txt'):
   target=args.output.parent/'licenses'/f'{name}.txt';target.parent.mkdir(exist_ok=True);target.write_bytes(file.read_bytes())
print(f'{len(fixture["queries"])} queries; {args.output.stat().st_size} compressed bytes')
