"""Frozen response decoding functions."""
import json
import re

def parse(raw):
 text=raw.strip()
 try:
  obj=json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
  if isinstance(obj,dict):return obj
 except (ValueError,TypeError):pass
 # Recover only fully emitted JSON values; never invent omitted question content.
 out={}
 for key in ['question','analysis','choice','issues','control_violates','draft_valid','templates','A_errors','B_errors','answers','insufficient']:
  m=re.search(r'"'+key+r'"\s*:\s*',text)
  if m:
   try:out[key]=json.JSONDecoder().raw_decode(text[m.end():])[0]
   except (ValueError,TypeError):pass
 return out

def question(raw):
 q=parse(raw).get('question','')
 return q.strip() if isinstance(q,str) else ''
